"""Predict a rival's reply from the public prefix and our own remaining forces."""

from math import log1p

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import Evidence, turns
from junqi.search.guard import entrances
from junqi.search.sampling import supported

WIDTH = 46


def distance(i, j):
    return (abs(i // 5 - j // 5) + abs(i % 5 - j % 5)) / 15


def encode(board, history, quiet):
    """Our move has just completed. Never query the opponent's actual legal set."""
    if (
        not history
        or history[-1][0]
        or any(x < 0 and x not in (-12, -13) for x in board)
    ):
        raise ValueError("expected masked board immediately after our move")
    ev = Evidence(history, stable_sampling=True)
    ranks = supported(ev)
    b = list(board)
    for i, options in ranks.items():
        if b[i] >= 0:
            raise ValueError("inconsistent occupancy")
        b[i] = -min(options)
    # The minimum rank has the union of legal moves of this token. A railway
    # turn is possible only for an engineer, independent of the other pieces.
    actions = moves(b, 1)
    occupied = {i for i, z in enumerate(b) if z}
    _, src, dst, outcome, *_ = history[-1]
    previous = history[-2] if len(history) > 1 else None
    flag = b.index(12)
    home = entrances(flag)
    goal = entrances(b.index(-12)) if -12 in b else entrances(1) | entrances(3)
    attacked = {j for _, j in moves(b, 0)}
    own_steps = {j: 0 for j, r in enumerate(b) if r > 0}
    for away, i, j, result, *_ in reversed(history[-16:]):
        if not away and j in own_steps and result in (0, 1):
            own_steps[j] += 1
    flag_visible = any(e[5] >= 0 for e in history)
    rows = []
    for i, j in actions:
        token = ev.at[i]
        detour = turns(i, j, occupied)
        opts = ranks[i]
        if detour and 1 not in opts:
            raise ValueError("impossible railway reply")
        target = b[j]
        row = [
            i // 5 / 11,
            j // 5 / 11,
            abs(i % 5 - 2) / 2,
            abs(j % 5 - 2) / 2,
            distance(i, j),
            distance(i, flag),
            distance(j, flag),
            distance(i, dst),
            distance(j, dst),
            i in CAMPS,
            j in CAMPS,
            j in BASES,
            i in home,
            j in home,
            i in goal,
            j in goal,
            i in attacked,
            j in attacked,
            i < 10,
            j >= 50,
            detour,
            len(opts) / 12,
            min(opts) / 12,
            max(opts) / 12,
            1 in opts,
            10 in opts,
            11 in opts,
            ev.steps[token] > 0,
            log1p(ev.steps[token]) / 3,
            log1p(ev.kills[token]) / 2,
            target > 0,
            target == 12,
            target == 11,
            target == 10,
            target == 1,
            target / 12,
            own_steps.get(j, 0) > 0,
            j == src,
            j == dst,
            previous is not None and previous[2] == i,
            previous is not None and previous[1] == j,
            flag_visible,
            -12 in b,
            outcome == 1,
            quiet / 12,
            len(history) / 90,
        ]
        rows.append(row)
    return list(actions), rows


class Reaction(nn.Module):
    """One score per feasible reply, normalized only against replies in that position."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


@torch.no_grad()
def probabilities(net, board, history, quiet):
    actions, x = encode(board, history, quiet)
    if not actions:
        return {}
    scores = net(torch.tensor(x, dtype=torch.float32))
    return dict(zip(actions, scores.double().softmax(0).tolist(), strict=True))
