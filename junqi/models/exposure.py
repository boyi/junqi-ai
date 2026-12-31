"""Forecast the consequences of a quiet officer move from our own view."""

from math import log1p

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import CAMPS
from junqi.models.survivor import evidence
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.sampling import supported

WIDTH = 32


def eligible(board, m):
    i, j = m
    return 6 <= board[i] <= 8 and not board[j] and j not in CAMPS


def paths(board, m):
    """Higher officers all have the same geometry, unlike turning engineers."""
    i, j = m
    b = after([x if x >= 0 else -2 for x in board], i, j)
    for a, dest in moves(b, 1):
        if dest != j:
            continue
        # Vacating the attacker's origin can open a railway for the reply.
        reply = after(b, a, j)
        back = [reply[u] for u, d in moves(reply, 0) if d == j]
        yield a, max([board[i], *back])


@torch.no_grad()
def encode(actor, v, m):
    check(v)
    if m not in v.actions or not eligible(v.board, m):
        raise ValueError("expected a quiet officer move")
    i, j = m
    sources = [(a, r) for a, r in paths(v.board, m) if r < 9]
    if not sources:
        return
    ev = Evidence(v.history, stable_sampling=True)
    known = supported(ev)
    threats = [(a, r) for a, r in sources if any(r < q <= 9 for q in known[a])]
    if not threats:
        return
    raw = evidence(actor, v, ev)
    last = v.history[-1] if v.history else None

    def features(a, r):
        t = ev.at[a]
        p = raw[ORIGINS.index(t)].tolist()
        ranks = known[a]
        z = sum(p[q - 1] for q in ranks)
        risk = sum(p[q - 1] for q in ranks if r < q <= 9) / z
        recent = bool(last and last[2] == a)
        return [
            risk,
            p[8],
            p[7],
            p[6],
            p[9],
            min(ranks) / 12,
            len(ranks) / 12,
            float(recent),
            float(recent and last[3] == 1),
            log1p(ev.steps[t]),
            log1p(ev.kills[t]),
            float(a in CAMPS),
            a // 5 / 11,
            abs(a // 5 - j // 5) / 11,
            abs(a % 5 - j % 5) / 4,
            float(a // 5 == j // 5),
            r / 10,
        ]

    rows = sorted([features(*s) for s in threats], reverse=True)
    return rows[0] + [
        float(i in CAMPS),
        v.board[i] / 10,
        log1p(len(v.history)),
        v.quiet / 70,
        float(-12 in v.board),
        sum(x < 0 for x in v.board) / 25,
        sum(x > 0 for x in v.board) / 25,
        (j // 5 - i // 5) / 11,
        j // 5 / 11,
        abs(j % 5 - 2) / 2,
        float(len(v.history) >= 2 and v.history[-2][2] == i),
        len(rows) / 8,
        sum(row[0] for row in rows),
        max(row[8] for row in rows),
        max(row[10] for row in rows),
    ]


def model():
    return nn.Sequential(
        nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2)
    )


def load(path):
    states = torch.load(path, map_location="cpu", weights_only=True)
    if not states:
        raise ValueError("missing exposure weights")
    nets = []
    with torch.random.fork_rng(devices=[]):
        for state in states:
            net = model()
            net.load_state_dict(state)
            if not all(torch.isfinite(w).all() for w in net.parameters()):
                raise ValueError("invalid exposure weights")
            nets.append(net.eval().requires_grad_(False))
    return nets


@torch.no_grad()
def predict(nets, x):
    if x.ndim != 2 or x.shape[1] != WIDTH or not torch.isfinite(x).all():
        raise ValueError("invalid exposure input")
    y = torch.stack([net(x) for net in nets])
    return y[:, :, 0].sigmoid().mean(0), y[:, :, 1].mean(0)
