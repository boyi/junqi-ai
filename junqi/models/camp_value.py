"""Predict a response, our continuation and relative terminal score before moving.

The actor integrates over compatible public observations. Only the training loss
indexes the one which occurred. No outcome or sampled army is an input.
"""

from math import fsum, isclose, isfinite, log
from typing import NamedTuple

import torch
from torch import nn

from junqi.models.formation import restore_into
from junqi.models.intent_value import WIDTH as BASE
from junqi.search.camp_reply import BRANCH, PLAN

WIDTH = BASE + len(PLAN)
SEEDS = (87011, 87013, 87017, 87019)
PHASES = ("blocked", "probe", "original", "other")


class Batch(NamedTuple):
    base: torch.Tensor
    x: torch.Tensor
    prior: torch.Tensor

    def select(self, ids):
        return Batch(*(t[ids] for t in self))


class Output(NamedTuple):
    replies: torch.Tensor
    conditional: torch.Tensor
    points: torch.Tensor

    def marginal(self):
        prob = self.replies.softmax(1)
        phase = self.conditional.softmax(2)
        joint = prob[:, :, None] * phase
        return prob, joint.sum(1), (joint * self.points).sum((1, 2))


def inputs(groups):
    """Batch from projected replies only. Padded positions always have zero probability."""
    n = len(groups)
    width = max(len(records) for _, records in groups)
    x = torch.zeros(n, width, len(BRANCH))
    prior = torch.full((n, width), -torch.inf)
    base = torch.tensor([v for v, _ in groups], dtype=torch.float32)
    for i, (_, records) in enumerate(groups):
        k = len(records)
        if not isclose(fsum(q for q, _ in records), 1.0, abs_tol=1e-8) or any(
            q <= 0 or not isfinite(q) for q, _ in records
        ):
            raise ValueError("invalid branch weights")
        x[i, :k] = torch.tensor([t for _, t in records], dtype=torch.float32)
        prior[i, :k] = torch.tensor([log(q) for q, _ in records])
    if (
        base.shape != (n, WIDTH)
        or not torch.isfinite(base).all()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("invalid approach features")
    return Batch(base, x, prior)


def feasible(x):
    """Restrict only those phases we can settle using the hypothetical public event."""
    known = x[..., BRANCH.index("has_reply_search")].bool()
    available = x[..., BRANCH.index("probe_available")].bool()
    original = x[..., BRANCH.index("old_available")].bool()
    probe = x[..., BRANCH.index("search_probe")].bool()
    returned = x[..., BRANCH.index("search_old")].bool()
    reveal = x[..., BRANCH.index("new_flag")].bool()
    options = torch.stack(
        (
            ~available,
            available & (~known | probe),
            available & original & (~known | returned),
            available & (~known | (~probe & ~returned)),
        ),
        -1,
    )
    # This event would reveal an as yet unknown flag. Do not condition on its square.
    return options | reveal.unsqueeze(-1)


class ReplyValue(nn.Module):
    def __init__(self, *, free=False):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.free = free
        self.encoder = nn.Sequential(nn.Linear(WIDTH, 16), nn.Tanh())
        # One common set of weights for every square and public response.
        self.context = nn.Linear(16, 12)
        self.branch = nn.Linear(len(BRANCH), 12, bias=False)
        self.head = nn.Linear(12, 1 + 2 * len(PHASES))

    def forward(self, data):
        h = self.encoder(((data.base - self.mean) / self.scale).clamp(-4, 4))
        both = torch.tanh(self.branch(data.x) + self.context(h)[:, None, :])
        value = self.head(both)
        d = len(PHASES)
        phase = value[:, :, 1 : 1 + d]
        if not self.free:
            phase = phase.masked_fill(~feasible(data.x), -torch.inf)
        return Output(
            data.prior + value[:, :, 0],
            phase,
            value[:, :, 1 + d :].tanh(),
        )


def restore(states, *, free=False):
    if not isinstance(states, list) or len(states) != len(SEEDS):
        raise ValueError("invalid response model count")
    group = []
    for weights in states:
        model = restore_into(ReplyValue(free=free), weights)
        if (model.scale < 0.1).any():
            raise ValueError("invalid feature scale")
        group.append(model)
    return group


@torch.no_grad()
def estimate(group, data):
    values = [model(data).marginal() for model in group]
    mass, phases, points = (torch.stack(rows) for rows in zip(*values, strict=True))
    return mass.mean(0), phases.mean(0), points.T


def predict(group, features, forecast, tree):
    batch = inputs(
        [
            (
                features + forecast.features + tree.plan,
                [(o.mass, o.features) for o in tree.replies],
            )
        ]
    )
    q, p, g = estimate(group, batch)
    return tuple(q[0].tolist()), tuple(p[0].tolist()), tuple(g[0].tolist())
