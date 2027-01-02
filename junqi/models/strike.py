"""Calibrate enemy ranks at a proposed bomb attack, from the actor's view only."""

import json
from dataclasses import dataclass
from math import exp, fsum, log
from pathlib import Path

import torch

from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import RANKS, Evidence
from junqi.search.paired_reply import check
from junqi.search.riposte import belief
from junqi.search.sampling import supported

LIMIT = 40
SCALE = 100000
DEFAULT = Path("configs/strike178.json")


def features(v, ev, m, j, prior):
    """One live target, including its route and options our actor can see."""
    check(v)
    token = ev.at[j]
    b = v.board
    route = []
    pos = token
    for k, (s, x, y, c, *_rest) in enumerate(v.history):
        if s and x == pos:
            route.append((k, x, y, c))
            pos = y
    if pos != j:
        raise ValueError("target track broken")
    ranks = {b[x] for x, y in v.actions if y == j}
    k, x, y, c = route[-1] if route else (-9, j, j, 0)
    return [
        int(t)
        for t in (
            True,
            m[1] == j,
            bool(route),
            ev.kills[token] > 0,
            ev.kills[token] > 1,
            len(route) > 1,
            len(route) > 2,
            k == len(v.history) - 1,
            k >= len(v.history) - 5,
            bool(c),
            x in CAMPS,
            y // 5 > x // 5,
            y // 5 < x // 5,
            abs(y // 5 - x // 5) > 1,
            x % 5 != y % 5,
            any(src in CAMPS or dest in CAMPS for _, src, dest, _ in route),
            token % 5 == j % 5,
            token % 5 in (0, 4),
            token % 5 == 2,
            j % 5 in (0, 4),
            j % 5 == 2,
            j >= 30,
            j >= 40,
            len(v.history) < 8,
            len(v.history) < 16,
            b.count(10) == 1,
            v.quiet > 0,
            any(t < 10 for t in ranks),
            any(t in (2, 3, 4) for t in ranks),
            any(7 <= t <= 9 for t in ranks),
            *(token // 5 == row for row in range(6)),
            *(
                token // 5 == row and abs(token % 5 - 2) == col
                for row in (3, 4, 5)
                for col in (0, 1, 2)
            ),
            *(t in ranks for t in range(1, 10)),
        )
    ] + list(prior)


@torch.no_grad()
def targets(search, v, m):
    check(v)
    i, j = m
    if m not in v.actions or v.board[i] != 10 or v.board[j] != -13:
        raise ValueError("expected a bomb attacking a hidden piece")
    if j in BASES:
        return {}
    ev = Evidence(v.history, stable_sampling=True)
    known = supported(ev)
    rows = belief(search, v, ev, known)
    result = {}
    for x, y in v.actions:
        if x == i and v.board[y] == -13 and y not in BASES:
            p = tuple(rows[y].get(r, 0.0) for r in RANKS)
            result[y] = (features(v, ev, m, y, p), p)
    return result


@dataclass(frozen=True)
class Model:
    weights: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if len(self.weights) != len(RANKS) or any(
            len(row) != 66 or any(type(w) is not int for w in row)
            for row in self.weights
        ):
            raise ValueError("expected 12 by 66 integer calibration weights")

    @classmethod
    def load(cls, path=DEFAULT):
        data = json.loads(path.read_text())
        return cls(tuple(tuple(w) for w in data["weights"]))

    def predict(self, row):
        x, p = row
        if not any(p):
            raise ValueError("empty rank distribution")
        logits = [
            log(max(a, 1e-9))
            + fsum(t * w for t, w in zip(x, weights, strict=True)) / SCALE
            if a
            else -float("inf")
            for a, weights in zip(p, self.weights, strict=True)
        ]
        peak = max(logits)
        values = [exp(z - peak) for z in logits]
        total = fsum(values)
        return tuple(a / total for a in values)
