"""Score all tactical defences before dropping moves with no root visits."""

from itertools import combinations
from math import log
from random import Random
from zlib import crc32

import torch
from torch import nn

from junqi._engine import raids
from junqi.envs.game import CAMPS
from junqi.search.coverage import one_ply
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import combat
from junqi.search.sampling import Sampler


DRAWS = 16
WIDTH = 19
QUARTETS = torch.tensor(list(combinations(range(DRAWS), 4)))


def options(v, guard, breaches):
    """Keep the existing hard constraints, even for off-policy alternatives."""
    if v.quiet >= 24 or guard.danger or guard.forced:
        return []
    wins, losses, _ = terminal_moves(v, guard)
    if wins:
        return []
    return sorted(guard.allowed - losses - breaches)


def sample(v, evidence, rows, *, tag="defence", count=DRAWS):
    # The only seed inputs are the player's own observation and transcript.
    rng = Random(crc32(str((v.board, v.history, tag)).encode()))
    sampler = Sampler(evidence, rows)
    for _ in range(count):
        guess = sampler.draw(rng)
        board = list(v.board)
        for cell, token in evidence.at.items():
            board[cell] = -guess[token]
        yield board


def danger(v, boards, moves, search=raids):
    return [sum(group) for group in zip(
        *(search(board, v.quiet, moves) for board in boards), strict=True,
    )]


@torch.no_grad()
def features(value, v, moves, prior, boards, counts, *, pooled=False):
    """Every action shares the same hypothetical armies. No live referee."""
    if pooled and len(boards) != DRAWS:
        raise ValueError("pooling requires exactly 16 boards")
    # Canonical order makes even floating-point reduction order independent
    # of the presentation of the same multiset. Keep repeated draws.
    selected = sorted(boards) if pooled else boards[:4]
    positions = [one_ply(b, m, v.quiet) for b in selected for m in moves]
    live = [p for p in positions if isinstance(p, list)]
    scores = iter(value(torch.tensor(live)).sigmoid().tolist() if live else [])
    estimates = [next(scores) if isinstance(p, list) else p for p in positions]
    flag = v.board.index(12)
    weights = dict(zip(v.actions, prior, strict=True))
    data = []
    for k, (i, j) in enumerate(moves):
        prob = weights[i, j]
        outcomes = [0] * 5
        for b in boards:
            result = combat(b[i], -b[j]) if b[j] else 0
            outcomes[result] += 1
        q = estimates[k::len(moves)]
        data.append([
            counts[k] / len(boards), sum(q) / len(q), min(q), max(q),
            prob, log(max(prob, 1e-6)) / 14, v.board[i] / 10,
            i in CAMPS, j in CAMPS, i == flag - 10, j == flag - 10,
            i / 60, j / 60, v.quiet / 24, *(n / len(boards) for n in outcomes),
        ])
    x = torch.tensor(data, dtype=torch.float32)
    if not pooled:
        return x
    # Only columns 1:4 depend on the quartet. All other inputs (including
    # combat frequencies and alarm rates) still use the full shared batch.
    scores = torch.tensor(estimates, dtype=torch.float64).reshape(DRAWS, len(moves))
    groups = scores.T[:, QUARTETS]
    expanded = x[:, None, :].expand(-1, len(QUARTETS), -1).clone()
    expanded[:, :, 1] = groups.mean(-1)
    expanded[:, :, 2] = groups.amin(-1)
    expanded[:, :, 3] = groups.amax(-1)
    return expanded


class DefenceNet(nn.Module):
    """Share the action encoder. Separate terminal score and short raid heads."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.head = nn.Linear(24, 2)

    def forward(self, x):
        # Learn corrections to the short evaluation and empirical raid rate.
        baseline = x[..., [1, 0]].clamp(0.01, 0.99)
        return (baseline.logit() + self.head(self.encoder(x))).sigmoid()


def predict(model, x):
    """Average both nonlinear outputs before choosing a single action."""
    if x.ndim == 2:
        return model(x)
    return model(x).mean(dim=1, dtype=torch.float64)


def recommendation(model, x, i):
    """Rank by expected terminal score. Require both risk signals to improve."""
    value, calibrated = predict(model, x).unbind(-1)
    risk = x[:, 0] if x.ndim == 2 else x[:, 0, 0]
    possible = (risk < risk[i]) & (calibrated < calibrated[i])
    if not possible.any():
        return None
    j = int(value.masked_fill(~possible, -1).argmax())
    return j, float(value[j] - value[i]), float(calibrated[i] - calibrated[j])


@torch.no_grad()
def evaluate(
    model, value, v, prior, original, e, rows, moves, boards=None, draw=sample, pooled=False,
):
    """Inspect a proposal and its independent raid check from a single view."""
    if len(moves) < 2 or original not in moves:
        return
    i = moves.index(original)
    if boards is None:
        boards = list(draw(v, e, rows))
    if not any(raids(b, v.quiet, [original])[0] for b in boards):
        return
    counts = danger(v, boards, moves)
    if counts[i] == min(counts):
        return
    x = features(value, v, moves, prior, boards, counts, pooled=pooled)
    choice = recommendation(model, x, i)
    if choice is None:
        return
    j, gain, reduction = choice
    actions = [original, moves[j]]
    check = danger(v, draw(v, e, rows, tag="defence-check", count=32), actions)
    return dict(
        moves=actions, counts=[counts[i], counts[j]], check=check,
        gain=gain, reduction=reduction, choices=len(moves),
        accept=gain > 0.015 and check[0] > check[1],
    )


def rescore(
    model, value, v, prior, result, e, rows, guard, breaches, *,
    relay=False, balanced=False, pooled=False,
):
    moves = options(v, guard, breaches)
    if len(moves) < 2 or result.count(max(result)) != 1:
        return result
    i = result.index(max(result))
    if v.actions[i] not in moves:
        return result
    if balanced:
        from junqi.search.balanced import sample as draw
    else:
        draw = sample
    boards = list(draw(v, e, rows))
    info = evaluate(model, value, v, prior, v.actions[i], e, rows, moves, boards, draw, pooled)
    if info and info["accept"]:
        j = v.actions.index(info["moves"][1])
        result = result.copy()
        result[i], result[j] = result[j], result[i]
        i = j
    if relay:
        from junqi.search.relay import propose

        plan = propose(model, value, v, prior, v.actions[i], e, rows, moves, boards, draw, pooled)
        if plan and plan["accept"]:
            j = v.actions.index(plan["moves"][1])
            result = result.copy()
            result[i], result[j] = result[j], result[i]
    return result
