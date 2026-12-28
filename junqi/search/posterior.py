"""Conditional distribution of flag and mines after a breach of the three-mine shield."""

from functools import lru_cache
from math import isfinite, log, log1p

import torch

from junqi._engine import moves
from junqi.search.evidence import ORIGINS
from junqi.search.joint import FLAGS, LAYOUTS, MINES, NEAR, feasible
from junqi.search.minefield import MOBILE
from junqi.search.sampling import opening

SHIELDS = tuple(k for k, n in enumerate(NEAR) if n == 3)
WIDTH = 11


def compatible(domains, k):
    flag, *mines = LAYOUTS[k]
    if 12 not in domains[flag] or not all(11 in domains[j] for j in mines):
        return False
    return all(i in LAYOUTS[k] or not MOBILE.isdisjoint(domains[i]) for i in range(10))


def domains(ev):
    return tuple(frozenset(ev.options[t]) for t in ORIGINS)


def intact(options):
    """True if even one complete matching with all three entrances mined remains."""
    local = tuple(k for k in SHIELDS if compatible(options, k))
    return bool(feasible(options, local))


@lru_cache(maxsize=512)
def layouts(options):
    local = tuple(k for k in range(len(LAYOUTS)) if compatible(options, k))
    ids = feasible(options, local)
    if not ids:
        raise ValueError("no compatible flag and mine placements")
    return ids


def exposure(v):
    """Count unplayed opportunities, assuming an ordinary officer at each origin.

    Recreate only occupancy and friendly ranks, including at earlier times.
    A possible move passed up is soft evidence. It never rules out a rank.
    """
    board = opening(v)
    for i in ORIGINS:
        board[i] = -2
    active = set(range(10))
    mobile, attacks, turns = [0] * 10, [0] * 10, [0] * 10
    for away, i, j, result, *_ in v.history:
        if away:
            free, hit = set(), set()
            for a, b in moves(board, 1):
                if a in active:
                    free.add(a)
                    if board[b] > 0:
                        hit.add(a)
            for a in active:
                turns[a] += 1
                mobile[a] += a in free
                attacks[a] += a in hit
            active.discard(i)
        elif result and result != 2:
            active.discard(j)
        if result != 2:
            board[j] = 0 if result == 3 else board[i]
        board[i] = 0
    return list(zip(turns, mobile, attacks, strict=True))


def inputs(v, ev, pred):
    """A row for each original rear piece. Captured pieces still occupy slots."""
    data = []
    for i, (turns, free, hits) in enumerate(exposure(v)):
        row = pred[i]
        mobile = max(sum(row[:10]), 1e-8)
        mine, flag = [log(max(p, 1e-8) / mobile) / 6 for p in row[10:]]
        data.append(
            [
                mine,
                flag,
                float(i in (0, 4)),
                float(i == 2),
                float(i in (5, 9)),
                float(i == 7),
                float(i in (6, 8)),
                float(i not in ev.location),
                log1p(turns),
                log1p(free),
                log1p(hits),
            ]
        )
    return data


def logits(rows, w):
    """Score 168 possible layouts, with one shared weight vector for mine sites."""
    mines = (rows @ w[:WIDTH]) @ MINES.T
    flags = rows[:, :, 1] @ FLAGS.T
    return mines + flags * w[WIDTH] + w[WIDTH + 1 :][NEAR.long()]


def load(coef):
    if len(coef) != WIDTH + 5 or not all(isfinite(x) and abs(x) <= 32 for x in coef):
        raise ValueError("invalid posterior coefficients")
    return torch.tensor(coef, dtype=torch.float32)


def eligible(v, guard, move):
    i, j = move
    return (
        not guard.danger
        and not guard.forced
        and v.quiet < 24
        and 7 <= v.board[i] <= 9
        and j < 10
        and j not in (1, 3)
        and v.board[j] == -13
        and not v.moved[j]
        and 11 in guard.known[j]
        and len(guard.known[j]) > 1
    )


@torch.no_grad()
def update(v, ev, pred, weights, *, require_breach=True):
    options = domains(ev)
    if require_breach and intact(options):
        return pred
    ids = list(layouts(options))
    rows = torch.tensor([inputs(v, ev, pred)], dtype=torch.float32)
    probs = logits(rows, weights)[0, ids].double().softmax(0)
    mine = (probs @ MINES[ids].double()).tolist()
    flag = (probs @ FLAGS[ids].double()).tolist()
    result = list(pred)
    for i, (m, f) in enumerate(zip(mine, flag, strict=True)):
        # Sums of disjoint softmax columns can overshoot one by an ulp.
        m = min(1.0, m)
        f = min(1.0 - m, f)
        # Preserve conditional officer odds. Never turn an impossible mobile
        # rank into a legal identity even when all raw logits underflow.
        allowed = MOBILE.intersection(options[i])
        raw = [
            max(p, 1e-8) if rank in allowed else 0.0
            for rank, p in enumerate(pred[i][:10], 1)
        ]
        scale = max(0.0, 1.0 - m - f) / max(1e-8, sum(raw))
        result[i] = [min(1.0, x * scale) for x in raw] + [m, f]
    return result
