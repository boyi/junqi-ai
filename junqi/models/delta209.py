"""Predict the paired return of hitting an intruder instead of keeping the initiative."""

from math import log, prod

import torch
from torch import nn

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import CAMPS
from junqi.models import battle202, retaliation203
from junqi.models.tactics import features
from junqi.search.guard import entrances
from junqi.search.paired_reply import check


def pressure(v, m, rows):
    """Geometry if the mover survives. Capture probabilities are separate inputs."""
    i, j = m
    b = list(v.board)
    rank = b[i]
    b[i], b[j] = 0, rank
    own = moves(b, 0)
    # Give each surviving enemy its most mobile supported rank for reach only.
    other = moves([-min(rows[x]) if r < 0 else r for x, r in enumerate(b)], 1)
    targets = {x for x in (1, 3) if b[x] < 0 and 12 in rows[x]}
    goal = set().union(*(entrances(x) for x in targets))
    gate = entrances(b.index(12))
    access = {y for x, y in own if y in targets}
    support = {x for x, y in own if y in goal}
    threats = {x for x, y in other if y in gate}
    replies = battle202.threats(v.board, i, j, rows)
    return [
        len(own) / 60,
        len(other) / 60,
        len(access) / 2,
        len(support) / 8,
        len(threats) / 8,
        int(any(x == j and y in targets for x, y in own)),
        int(any(x == j and y in goal for x, y in own)),
        int(any(x == j and y in gate for x, y in own)),
        int(any(b[y] == 12 for x, y in other)),
        int(any(b[y] == 11 and 1 in rows[x] for x, y in other)),
        int(rank == 10),
        int(i in CAMPS),
        1 - prod(1 - p for p in replies),
        max(replies, default=0),
        int(any(x == j and b[y] < 0 for x, y in own)),
        int(any(x == v.history[-1][2] and b[y] > 0 for x, y in other)),
    ]


@torch.no_grad()
def encode(actor, pair):
    v, hit, quiet = pair.view, pair.hit, pair.quiet
    check(v)
    if (
        hit not in v.actions
        or quiet not in v.actions
        or v.board[hit[1]] != -13
        or v.board[quiet[1]]
        or hit[1] != v.history[-1][2]
    ):
        raise ValueError("invalid comparison")
    ev, rows = battle202.beliefs(actor.search, v)
    prior = neural_prior(actor, v)
    tactical = features(v, [x for x in (1, 3) if 12 in rows.get(x, ())])
    x = battle202.encode(v, ev, rows, hit) + retaliation203.context(v, hit, rows)
    for m in (hit, quiet):
        i = v.actions.index(m)
        x.extend(
            [
                prior[i],
                log(max(prior[i], 1e-8)) / 10,
                *tactical[i],
                *pressure(v, m, rows),
            ]
        )
    x.extend(
        [
            int(hit[0] == quiet[0]),
            int(v.history[-1][3] == 1),
            v.history[-1][4] / 12,
            int(-12 in v.board),
            sum(1 <= r <= 10 for r in v.board) / 22,
            int(1 in v.board),
            int(10 in v.board),
            int(9 in v.board),
        ]
    )
    return x


class Delta(nn.Module):
    """The first output is the signed gain. Auxiliary targets are training-only."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(
            nn.Linear(width, 32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 7),
        )

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-5, 5)).tanh()


WIDTH = 150
SEEDS = (20901, 20902, 20903, 20904)


def predict(nets, x):
    return torch.stack([net(x)[:, 0] for net in nets]).mean(0)


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    nets = nn.ModuleList(Delta(WIDTH) for _ in SEEDS)
    nets.load_state_dict(d, strict=True)
    if not all(torch.isfinite(t).all() for t in nets.state_dict().values()):
        raise ValueError("invalid weights")
    return nets.eval()
