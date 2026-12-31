"""Distil 061's masked responses. Graph edges represent roads and straight rails."""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from junqi.models.continuation import geometry
from junqi.models.informed import PRIOR
from junqi.models.policy import encode, terrain
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check


class Batch(NamedTuple):
    state: torch.Tensor
    track: torch.Tensor
    actions: torch.Tensor
    tactics: torch.Tensor
    baseline: torch.Tensor


def tracks(v):
    check(v)
    x = np.zeros((60, 16), dtype=np.float32)
    e = Evidence(v.history)
    for cell, origin in e.at.items():
        possible = e.options[origin]
        x[cell, :8] = [
            min(1.0, e.steps[origin] / 6),
            min(1.0, e.kills[origin] / 3),
            min(possible) / 12,
            max(possible) / 12,
            1 in possible,
            9 in possible,
            10 in possible,
            11 in possible,
        ]
    for age, (_, i, j, result, rank, *_) in enumerate(v.history[::-1][:6]):
        w = 0.55**age
        x[i, 8] += w
        x[j, 9] += w
        x[j, 10 + result] += w
        x[j, 15] += w * rank / 12
    return x


@torch.no_grad()
def inputs(replies, views):
    x = torch.from_numpy(np.stack([tracks(v) for v in views]))
    data = encode(views, informed=True)
    return Batch(data.state, x, data.actions, data.tactics, replies(data))


class Response(nn.Module):
    """Calibrate a frozen fast policy with public track, board and action features."""

    def __init__(self):
        super().__init__()
        road, rail = geometry()
        self.register_buffer("road", road, persistent=False)
        self.register_buffer("rail", rail, persistent=False)
        self.register_buffer("terrain", terrain(), persistent=False)
        self.piece = nn.Embedding(15, 8)
        self.project = nn.Linear(8 + 5 + 1 + 16, 24)
        self.layers = nn.ModuleList(nn.Linear(72, 24) for _ in range(2))
        self.score = nn.Sequential(
            nn.Linear(48 + len(PRIOR) + 1, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, d):
        n = len(d.state)
        a = self.piece(d.state[:, :60])
        x = torch.cat(
            (
                a,
                self.terrain.expand(n, -1, -1),
                d.state[:, 60:120, None].float(),
                d.track,
            ),
            dim=-1,
        )
        h = torch.tanh(self.project(x))
        for layer in self.layers:
            h = h + torch.tanh(
                layer(torch.cat([h, self.road @ h, self.rail @ h], dim=-1))
            )
        rows = torch.arange(n, device=h.device)[:, None, None]
        ends = h[rows, d.actions].flatten(2)
        logp = d.baseline.log_softmax(1).clamp_min(-10).unsqueeze(2)
        z = self.score(torch.cat([ends, d.tactics, logp], dim=-1)).squeeze(-1)
        return d.baseline + z


@torch.no_grad()
def advance(model, replies, sims):
    live = [s for s in sims if not s.game.is_terminal()]
    if live:
        views = [s.decision() for s in live]
        ids = model(inputs(replies, views)).argmax(1).tolist()
        for s, v, k in zip(live, views, ids, strict=True):
            s.move(v.actions[k])


def load(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        model = Response()
    if not all(torch.isfinite(w).all() for w in state.values()):
        raise ValueError("invalid response policy")
    model.load_state_dict(state)
    return model.eval()
