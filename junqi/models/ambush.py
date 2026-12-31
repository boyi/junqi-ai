"""Forecast the offered piece and the strongest reply behind it from one seat."""

from math import log1p

import torch

from junqi._engine import moves
from junqi.envs.game import CAMPS
from junqi.models.survivor import evidence
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def offers(v):
    if not v.history or v.history[-1][3] or not v.history[-1][0]:
        return []
    j = v.history[-1][2]
    if v.board[j] != -13:
        return []
    attacks = [(x, y) for x, y in v.actions if y == j and 2 <= v.board[x] <= 9]
    return attacks if any(v.board[x] >= 7 for x, _ in attacks) else []


def sources(v, m):
    # A turning engineer cannot remove any of our eligible attackers.
    b = after([r if r >= 0 else -2 for r in v.board], *m)
    return [x for x, y in moves(b, 1) if y == m[1]]


def strongest(p, q):
    """Distribution of max(X,Y) for independent supports, including empty 0."""
    a = b = 0.0
    out = []
    for x, y in zip(p, q, strict=True):
        out.append(x * (b + y) + a * y)
        a += x
        b += y
    return out


def coords(i):
    return [i // 5 / 11, abs(i % 5 - 2) / 2, i in CAMPS]


@torch.no_grad()
def inputs(actor, v):
    check(v)
    actions = offers(v)
    if not actions:
        return {}
    e = Evidence(v.history, stable_sampling=True)
    legal = supported(e)
    probs = evidence(actor, v, e).tolist()

    def belief(cell):
        row = probs[ORIGINS.index(e.at[cell])]
        p = [x if i in legal[cell] else 0.0 for i, x in enumerate(row, 1)]
        z = sum(p)
        if not z:
            return [float(i in legal[cell]) / len(legal[cell]) for i in range(1, 13)]
        return [x / z for x in p]

    _, src, j, *_ = v.history[-1]
    t = e.at[j]
    target = belief(j)[:10]
    common = [
        *coords(src),
        *coords(j),
        *coords(t),
        log1p(e.steps[t]),
        log1p(e.kills[t]),
        log1p(len(v.history)),
        v.quiet / 20,
        sum(r > 0 for r in v.board) / 25,
        sum(r < 0 for r in v.board) / 25,
        len(actions),
        -12 in v.board,
    ]
    rows = {}
    for m in actions:
        i = m[0]
        pieces = sources(v, m)
        cover = [1.0] + [0.0] * 10
        for a in pieces:
            b = belief(a)
            cover = strongest(cover, [b[0] + sum(b[10:]), 0.0, *b[1:10]])
        row = [
            *target,
            *cover,
            *common,
            *coords(i),
            v.board[i] / 10,
            v.moved[i],
            len(pieces),
            sum(v.moved[a] for a in pieces),
            sum(a in CAMPS for a in pieces),
            max((v.board[a] for a, _ in actions if a != i), default=0) / 10,
        ]
        rows[m] = row
    return rows


WIDTH = 47
