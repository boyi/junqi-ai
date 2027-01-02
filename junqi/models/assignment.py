"""Estimate a change in final score for a same-target bomb swap."""

import json
from dataclasses import dataclass
from math import fsum
from pathlib import Path

import torch

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import Evidence, turns
from junqi.search.paired_reply import check
from junqi.search.riposte import belief
from junqi.search.sampling import supported

DEFAULT = Path("configs/assignment179.json")
SCALE = 100000


def profile(v, m, known, rows):
    """The surviving bomb, including cheap hits through a newly opened rail."""
    check(v)
    i, j = m
    b = list(v.board)
    b[i] = b[j] = 0
    reserve = b.index(10)
    destinations = {y for x, y in moves(b, 0) if x == reserve}
    targets = {y for y in destinations if b[y] == -13 and y not in BASES}
    for cell, ranks in known.items():
        if cell != j:
            b[cell] = -min(ranks)
    occupied = {x for x, r in enumerate(b) if r}
    threats = []
    for x, y in moves(b, 1):
        if y == reserve:
            cap = 1 if turns(x, y, occupied) else 6
            threats.append(fsum(p for r, p in rows[x].items() if r <= cap))
    return (
        int(reserve in CAMPS),
        int(any(v.moved[y] for y in targets)),
        max(
            (fsum(p for r, p in rows[y].items() if 7 <= r <= 9) for y in targets),
            default=0.0,
        ),
        max(threats, default=0.0),
        min(len(destinations), 10) / 10,
    )


@torch.no_grad()
def features(search, v, m, alt, kind):
    check(v)
    if kind not in ("more", "less") or m[1] != alt[1] or m == alt:
        raise ValueError("expected a same-target contrast")
    for a in (m, alt):
        if (
            a not in v.actions
            or v.board[a[0]] != 10
            or v.board[a[1]] != -13
            or a[1] in BASES
        ):
            raise ValueError("invalid bomb attack")
    ev = Evidence(v.history, stable_sampling=True)
    known = supported(ev)
    rows = belief(search, v, ev, known)
    before, after = (profile(v, move, known, rows) for move in (m, alt))
    # Signed intercept and opening term allow for a general coverage preference.
    sign = 1 if kind == "more" else -1
    return (
        sign,
        sign * int(len(v.history) < 8),
        *(y - x for x, y in zip(before, after, strict=True)),
    )


@dataclass(frozen=True)
class Model:
    weights: tuple[int, ...]

    def __post_init__(self):
        if len(self.weights) != 7 or any(type(w) is not int for w in self.weights):
            raise ValueError("expected seven integer coefficients")

    @classmethod
    def load(cls, path=DEFAULT):
        return cls(tuple(json.loads(path.read_text())))

    def gain(self, x):
        return fsum(w * t for w, t in zip(self.weights, x, strict=True)) / SCALE

    def accept(self, x):
        return self.gain(x) > 0.05
