"""Likelihood of a history when some of the rear pieces cannot move."""

from math import log1p

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import CAMPS
from junqi.search.joint import LAYOUTS, MINES

# Exclude both headquarters. Even mobile ranks cannot leave them.
SITES = (0, 2, 4, 5, 6, 7, 8, 9)
SIDE = len(SITES)
WIDTH = 24
EMPTY = (0.0,) * WIDTH


def alternatives(board, active, moved, last, ply, flags):
    """Score options before seeing the chosen action, assuming ordinary mobility.

    A possible railway turn also requires an accessible first edge. Its
    destination is unknown under this approximation, but the source is
    always counted as mobile. Only occupancy and public activity are used.
    """
    options = {}
    rest = hits = 0
    for a, b in moves(board, 1):
        if a in active:
            options.setdefault(a, []).append(b)
        else:
            rest += 1
            hits += board[b] > 0
    if not options:
        return None
    prev, battle = last
    common = (
        log1p(ply / 20),
        board.count(-2) / 25,
        board.count(2) / 25,
        log1p(rest),
        log1p(hits),
        len(options) / 8,
        float(battle),
        float(flags[0] >= 0),
        float(flags[1] >= 0),
        float(any(flags[0] in dest for dest in options.values())),
    )
    rows = []
    for i in SITES:
        if i not in options:
            rows.append(EMPTY)
            continue
        dest = options[i]
        victims = [j for j in dest if board[j] > 0]
        rows.append(
            (
                1.0,
                float(i >= 5),
                abs(i % 5 - 2) / 2,
                log1p(len(dest)),
                log1p(len(victims)),
                float(any(j in CAMPS for j in dest)),
                float(any(j in moved for j in victims)),
                float(prev in victims),
                float(flags[0] in victims),
                float(any(j < 10 for j in victims)),
                float(any(j >= 30 for j in dest)),
                float(any(j >= 30 for j in victims)),
                float(any(j >= 45 for j in dest)),
                float(
                    flags[1] >= 0 and i in (flags[1] - 1, flags[1] + 1, flags[1] + 5)
                ),
                *common,
            )
        )
    return rows


def decisions(history):
    """One row per opponent turn offering a previously unused rear source."""
    board = [0 if j in CAMPS else (-2 if j < 30 else 2) for j in range(60)]
    active = set(SITES)
    moved = set()
    last = (-1, False)
    flags = [-1, -1]
    for ply, (away, i, j, result, _, red, black) in enumerate(history):
        if away and active:
            x = alternatives(board, active, moved, last, ply, flags)
            choice = SITES.index(i) if i in active else SIDE
            if choice < SIDE and (x is None or not x[choice][0]):
                raise ValueError("missing public move source")
            if x is not None:
                yield x, choice
        if away:
            active.discard(i)
        elif result in (1, 3, 4):
            active.discard(j)
        piece, board[i] = board[i], 0
        moved.discard(i)
        if result != 2:
            board[j] = 0 if result == 3 else piece
            moved.discard(j)
            if result != 3:
                moved.add(j)
        if red >= 0:
            flags[0] = red
        if black >= 0:
            flags[1] = black
        last = (j, bool(result))


class Choice(nn.Module):
    """Eight source scores relative to all other legal moves combined."""

    def __init__(self):
        super().__init__()
        self.source = nn.Sequential(
            nn.Linear(WIDTH, 24),
            nn.SiLU(),
            nn.Linear(24, 12),
            nn.SiLU(),
            nn.Linear(12, 1),
        )

    def forward(self, x):
        z = self.source(x).squeeze(-1).clamp(-16, 12)
        return z.masked_fill(x[..., 0] == 0, -torch.inf)


def logits(model, x, available):
    z = model(x).masked_fill(~available, -torch.inf)
    return torch.cat([z, z.new_zeros((len(x), 1))], dim=1)


@torch.no_grad()
def evidence(model, history):
    """Log likelihood up to a common term on compatible flag/mine layouts.

    A source actually used cannot be mined under any feasible layout.
    Its numerator therefore cancels in the odds ratio. Retain per-source
    summaries to learn how much to trust repeated opportunities.
    """
    rows = list(decisions(history))
    summary = torch.zeros((25, 6), dtype=torch.float32)
    if not rows:
        return torch.zeros(len(LAYOUTS), dtype=torch.float64), summary
    x = torch.tensor([r for r, _ in rows], dtype=torch.float32)
    odds = model(x).double().exp()
    normalizer = 1 + odds.sum(1, keepdim=True)
    hazard = (odds / normalizer).clamp(0, 1 - 1e-12)
    # Only passes, never the time a source was played.
    chosen = torch.tensor([i for _, i in rows])[:, None]
    signal = -(-hazard).log1p() * (chosen != torch.arange(SIDE))
    stats = [
        signal.sum(0),
        signal.amax(0),
        signal[-3:].sum(0),
        (signal * (x[:, :, 4] > 0)).sum(0),
        (signal * x[:, :, 7]).sum(0),
        (signal * (chosen == SIDE)).sum(0),
    ]
    summary[list(SITES)] = torch.stack(stats, dim=1).log1p().float()
    return -(odds @ (1 - MINES[:, SITES]).double().T).log1p().sum(0), summary


def likelihood(model, history):
    return evidence(model, history)[0]


def restore(state):
    from junqi.models.formation import restore_into

    return restore_into(Choice(), state)
