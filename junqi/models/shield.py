"""Conditional minefield model using only the player's transcript of past events."""

from math import log1p

import torch
from torch import nn

from junqi._engine import moves
from junqi.models.army import REFLECT
from junqi.models.formation import BASIS, RIGHT, restore_into
from junqi.search.evidence import ORIGINS, RANKS, Evidence
from junqi.search.joint import LAYOUTS, MINES
from junqi.search.posterior import domains, layouts

STATIC = 12
# For each token, record movement, captures and time of first move. Each
# of three phases has a separate exposure to quiet moves and to attacks.
WIDTH = STATIC + 4 + 6


def history_features(history, evidence):
    """Count declined moves without using either player's initial ranks.

    Test an ordinary officer in each still untouched rear square. Its chance
    of being played depends on alternatives, so weight by the fraction of
    all hypothetical moves available from this particular origin.
    """
    board = [0] * 60
    for t in ORIGINS:
        board[t], board[59 - t] = -2, 2
    unused = set(range(10))
    first = {}
    at = {t: t for t in ORIGINS}
    passed = {t: [0.0] * 6 for t in ORIGINS}
    for ply, (away, i, j, outcome, *_) in enumerate(history):
        if away:
            token = at.pop(i)
            first.setdefault(token, ply + 1)
            unused.discard(i)
            if unused:
                legal = moves(board, 1)
                phase = 2 * (int(ply >= 20) + int(ply >= 48))
                for src, dst in legal:
                    if src in unused:
                        passed[src][phase + int(board[dst] > 0)] += 1 / len(legal)
            if outcome in (0, 1, 4):
                at[j] = token
        elif outcome and outcome != 2:
            unused.discard(j)
            del at[j]
        if outcome != 2:
            board[j] = 0 if outcome == 3 else board[i]
        board[i] = 0
    return [
        [float(r in evidence.options[t]) for r in RANKS]
        + [
            float(t not in evidence.location),
            log1p(evidence.steps[t]),
            log1p(evidence.kills[t]),
            log1p(first.get(t, 0)),
        ]
        + [log1p(20 * x) for x in passed[t]]
        for t in ORIGINS
    ]


def encode(history):
    ev = Evidence(history, stable_sampling=True)
    mask = torch.zeros(len(LAYOUTS), dtype=torch.bool)
    mask[list(layouts(domains(ev)))] = True
    return torch.tensor(history_features(history, ev)), mask


class Shield(nn.Module):
    """Tilt a learned opening prior by public evidence and a mobile-piece hazard."""

    def __init__(self):
        super().__init__()
        self.register_buffer("prior", torch.zeros(len(LAYOUTS)))
        self.token = nn.Sequential(nn.Linear(WIDTH, 16), nn.SiLU(), nn.Linear(16, 8))
        self.context = nn.Sequential(
            nn.Linear(25 * 8, 48), nn.SiLU(), nn.Dropout(0.12), nn.Linear(48, 14)
        )
        self.hazard = nn.Parameter(torch.full((6,), -1.5))

    def forward(self, rows, allowed):
        h = self.token(rows)
        sides = torch.stack((h, h[:, REFLECT]), 1)
        z = self.context(sides.flatten(2))
        logits = (
            (z @ BASIS.T)
            .gather(1, RIGHT.view(1, 1, -1).expand(len(h), 1, -1))
            .squeeze(1)
        )
        # Not moving an exposed token weakly favours an immobile piece.
        # The residual context can learn exceptions to this trend.
        exposure = rows[:, :10, -6:] @ nn.functional.softplus(self.hazard)
        logits = logits + self.prior + exposure @ MINES.T
        return logits.masked_fill(~allowed, -torch.inf)


def restore(state):
    return restore_into(Shield(), state)


@torch.no_grad()
def distribution(net, history):
    x, allowed = encode(history)
    return net(x[None], allowed[None])[0].double().softmax(0)
