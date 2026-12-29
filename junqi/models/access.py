"""Forecast the next four turns of a possible rear attack, using only prefix data."""

from math import log1p

import torch
from torch import nn

from junqi.envs.game import BASES, CAMPS
from junqi.models.shield import distribution
from junqi.search.guard import entrances
from junqi.search.joint import MINES, SHIELD

WIDTH = 24


@torch.no_grad()
def encode(net, v, old, g, cells, raw, prior):
    src, dst = old
    b = v.board
    flag = next((i for i, ranks in g.known.items() if ranks == {12}), None)
    around = entrances(flag) if flag is not None else set()
    policy = dict(zip(v.actions, prior, strict=True))
    layout = distribution(net, v.history)
    mines = layout @ MINES.double()
    full = float(layout @ SHIELD.double())
    n = sum(r == 1 and i not in BASES for i, r in enumerate(b))
    own = sum(1 <= r <= 10 and i not in BASES for i, r in enumerate(b))
    revealed = sum(ranks == {11} for ranks in g.known.values())
    row = []
    for j in cells:
        paths = raw.get(j, [])
        p = float(mines[j])
        ranks = g.known[j]
        features = [
            p,
            full,
            p * full,
            flag is not None,
            j in around,
            dst in around,
            j >= 5,
            j % 5 in (0, 4),
            j % 5 == 2,
            dst in CAMPS,
            src in CAMPS,
            dst < 10,
            (b[src] - 7) / 2,
            len(cells) / 5,
            len(ranks) / 12,
            revealed / 3,
            n / 3,
            own / 20,
            log1p(len(v.history) / 20),
            v.quiet / 12,
            policy[old],
            bool(paths),
            any(k == j for _, k in paths),
            max((policy[m] for m in paths), default=0.0),
        ]
        row.append((j, list(map(float, features))))
    return dict(row)


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH, 24), nn.Tanh(), nn.Linear(24, 4))

    def forward(self, x):
        return self.net(x)
