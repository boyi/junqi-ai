"""Predict ranks at tactical contact from a single player's public transcript."""

import torch
from torch import nn

from junqi.envs.game import CAMPS
from junqi.models.informed import COUNTS
from junqi.search.evidence import ORIGINS, RANKS
from junqi.search.sampling import token_support
from junqi.search.tracks import trace

LIMIT = 24
WIDTH = 50


def encode(v, ev, rows):
    """Rows are indexed by original square even after the piece dies."""
    support = token_support(ev)
    threats = {}
    for i, j in v.actions:
        if j in ev.at:
            threats.setdefault(j, set()).add(v.board[i])
    recent = {}
    for k, (tag, i, j, *_) in enumerate(trace(v.history)):
        if tag <= 25:
            recent[ORIGINS[tag - 1]] = (k, i, j)
    data = []
    for t, row in zip(ORIGINS, rows, strict=True):
        cell = ev.location.get(t)
        attacks = threats.get(cell, set())
        k, src, dst = recent.get(t, (-1, 0, 0))
        x = [
            float(cell is not None),
            min(ev.steps[t], 6) / 6,
            min(ev.kills[t], 4) / 4,
            min(len(v.history), LIMIT) / LIMIT,
            float(cell in CAMPS),
            float(cell is not None and cell >= 30),
            float(cell is not None and cell % 5 in (0, 4)),
            float(k >= 0 and k == len(v.history) - 1),
            (len(v.history) - k) / (LIMIT + 1),
            (dst // 5 - src // 5) / 11,
            abs(src % 5 - dst % 5) / 4,
            float(bool(attacks)),
            float(1 in attacks),
            float(10 in attacks),
            float(9 in attacks),
            float(bool(attacks & {7, 8})),
            min(len(attacks), 4) / 4,
        ]
        x += [int(t // 5 == r) for r in range(6)]
        x += [int(abs(t % 5 - 2) == c) for c in range(3)]
        x += [int(r in support[t]) for r in RANKS]
        data.append([*x, *row])
    return data


def quotas(p, steps):
    """Differentiable row/column scaling towards the sampler's rank inventory."""
    counts = p.new_tensor(COUNTS[1:])
    for _ in range(steps):
        p = p / p.sum(-1, keepdim=True)
        p = p * (counts / p.sum(-2, keepdim=True))
    return p / p.sum(-1, keepdim=True)


class Contact(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(WIDTH, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 12))
        self.power = nn.Parameter(torch.full((12,), 0.7))

    def forward(self, x):
        local = self.local(x)
        ctx = local.mean(-2, keepdim=True).expand_as(local)
        shift = self.head(torch.cat((local, ctx), -1))
        base = x[..., -12:].clamp_min(1e-7).log()
        logits = base * self.power.clamp(0.1, 2) + shift.clamp(-8, 8)
        return logits.masked_fill(x[..., -24:-12] == 0, -torch.inf).softmax(-1)


def restore(state):
    net = Contact()
    ref = net.state_dict()
    if not isinstance(state, dict) or state.keys() != ref.keys():
        raise ValueError("invalid contact state")
    for key, t in state.items():
        if (
            not isinstance(t, torch.Tensor)
            or t.shape != ref[key].shape
            or not t.is_floating_point()
            or not torch.isfinite(t).all()
            or t.abs().max() > 100
        ):
            raise ValueError("invalid contact parameters")
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)
