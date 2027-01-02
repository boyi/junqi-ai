"""Forecast a contact and its immediate counterattack, from a single observer."""

from base64 import b64decode, b64encode
from math import prod

import numpy as np
import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.paired_reply import check
from junqi.search.sampling import supported

CLASSES = ("clean", "exposed", "trade", "lost")


def beliefs(search, v):
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    legal = supported(ev)
    raw = posterior(search, v, ev, search.distribution(ev, v.history))
    mass = dict(zip(ORIGINS, raw.tolist(), strict=True))
    rows = {}
    for cell, token in ev.at.items():
        row = {r: max(1e-8, mass[token][r - 1]) for r in sorted(legal[cell])}
        total = sum(row.values())
        rows[cell] = {r: p / total for r, p in row.items()}
    return ev, rows


def threats(board, i, j, rows):
    """Which origins could capture or trade after we take j with a survivor?"""
    # All officers and bombs have the same geometry. Replacing all sources
    # at once preserves occupancy, including the vacated source and camps.
    after = list(board)
    rank = after[i]
    after[i], after[j] = 0, rank

    def sources(piece):
        b = [-piece if r < 0 else r for r in after]
        return {x for x, y in moves(b, 1) if y == j}

    regular = sources(2)
    engineers = sources(1)
    ps = []
    for x in sorted(regular | engineers):
        p = sum(
            prob
            for r, prob in rows[x].items()
            if r <= 10
            and x in (engineers if r == 1 else regular)
            and combat(r, rank) in (1, 3)
        )
        if p:
            ps.append(min(1.0, p))
    return ps


def distribution(rank, target, ps):
    # The baseline treats the potential rescuers as independent, but mutually
    # exclusive ranks of one rescuer are summed before taking the product.
    result = [0.0] * 4
    survives = prod(1.0 - p for p in ps)
    for r, weight in target.items():
        c = combat(rank, r)
        if c == 4:
            result[0] += weight
        elif c == 1:
            result[0] += weight * survives
            result[1] += weight * (1 - survives)
        else:
            result[2 if c == 3 else 3] += weight
    return result


def encode(v, evidence, rows, action):
    i, j = action
    rank = v.board[i]
    token = evidence.at[j]
    target = rows[j]
    ps = threats(v.board, i, j, rows)
    base = distribution(rank, target, ps)
    # All features respect a left-right reflection except for any asymmetry
    # already present in 191's rank posterior.
    last = v.history[-1] if v.history else None
    x = [
        *base,
        *[target.get(r, 0.0) for r in range(1, 13)],
        *[float(rank == r) for r in range(1, 11)],
        *[float(r in target) for r in range(1, 13)],
        min(1.0, len(v.history) / 150),
        v.quiet / 70,
        min(1.0, evidence.steps[token] / 6),
        min(1.0, evidence.kills[token] / 3),
        float(bool(last and last[0] and last[2] == j)),
        float(i in CAMPS),
        float(j in BASES),
        i // 5 / 11,
        j // 5 / 11,
        token // 5 / 5,
        abs(i % 5 - 2) / 2,
        abs(j % 5 - 2) / 2,
        abs(token % 5 - 2) / 2,
        float((i % 5 - 2) * (j % 5 - 2) > 0),
        min(1.0, len(ps) / 4),
        max(ps, default=0.0),
        min(1.0, sum(ps) / 3),
        len(rows) / 25,
        sum(t > 0 for t in v.board) / 25,
        min(1.0, sum(dst == j for _, dst in v.actions) / 4),
    ]
    if len(x) != WIDTH:
        raise ValueError("changed feature dimension")
    return x


WIDTH = 58


@torch.no_grad()
def contacts(search, v):
    check(v)
    actions = [(i, j) for i, j in v.actions if v.board[j] < 0]
    if not actions:
        return {}
    ev, rows = beliefs(search, v)
    return {m: encode(v, ev, rows, m) for m in actions}


class Forecast(nn.Module):
    """Learn a bounded correction to the public prior, keeping exact zeros."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 4),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        p = x[:, :4]
        shift = 4 * torch.tanh(self.net(x) / 4)
        return (p.clamp_min(1e-9).log() + shift).masked_fill(p == 0, -torch.inf)


def pack(model):
    """Portable, lossless float32 checkpoint. Each tensor is little-endian, C order."""
    return {
        name: {
            "shape": list(t.shape),
            "f32le": b64encode(t.cpu().numpy().astype("<f4").tobytes()).decode("ascii"),
        }
        for name, t in model.state_dict().items()
    }


def load(values):
    model = Forecast()
    state = model.state_dict()
    if values.keys() != state.keys():
        raise ValueError("different parameters")
    for name, t in state.items():
        entry = values[name]
        data = b64decode(entry["f32le"], validate=True)
        if entry["shape"] != list(t.shape) or len(data) != t.numel() * 4:
            raise ValueError("wrong parameter shape")
        a = np.frombuffer(data, dtype="<f4").astype(np.float32, copy=True)
        if not np.isfinite(a).all():
            raise ValueError("nonfinite parameters")
        state[name] = torch.from_numpy(a).view_as(t)
    model.load_state_dict(state)
    return model.eval()
