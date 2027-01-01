"""Estimate pressure lost to a rescue using one fixed route across hidden layouts."""

from dataclasses import dataclass
from functools import lru_cache

import torch

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.models.informed import COUNTS
from junqi.search import margin, paired_reserve
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.guard import after, entrances
from junqi.search.paired_reply import check

DRAWS = 32
SEED = 16001
DEPTH = 4
MODES = ("front", "route", "support", "both", "priority")


@dataclass(frozen=True)
class Route:
    path: tuple[int, ...]
    count: int


@dataclass(frozen=True)
class Pressure:
    lead: tuple[Route, ...]
    backup: tuple[Route, ...]

    def curve(self, two):
        return tuple(
            a.count + (b.count if two else 0)
            for a, b in zip(self.lead, self.backup, strict=True)
        )


@dataclass(frozen=True)
class Decision:
    old: Pressure
    new: Pressure
    front: bool
    covers: bool

    def costs(self, two):
        a, b = self.old.curve(two), self.new.curve(two)
        # Require a lead at some deadline without trailing at any earlier one.
        for x, y in zip(a, b, strict=True):
            if x < y:
                return False
            if x - y >= DRAWS // 4:
                return True
        return False

    def rescue(self, mode):
        if mode == "priority":
            return self.covers or not self.front
        if mode == "front":
            return not self.front
        if mode == "route":
            return not self.costs(False)
        if mode == "support":
            return not self.costs(True)
        if mode == "both":
            return not (self.front or self.costs(True))
        raise ValueError("unknown tempo mode")


def masks(v, worlds):
    """Index sampled opponents by *current* square, including the hidden flag."""
    check(v)
    if len(worlds) != DRAWS:
        raise ValueError("wrong sample size")
    ev = Evidence(v.history)
    if set(ev.at) != {i for i, x in enumerate(v.board) if x < 0}:
        raise ValueError("inconsistent visible position")
    stock = sorted(rank for rank, count in enumerate(COUNTS) for _ in range(count))
    if any(
        sorted(-b[t] for t in ORIGINS) != stock
        or any(-b[t] not in ev.options[t] for t in ORIGINS)
        for b in worlds
    ):
        raise ValueError("incompatible rank or stock")
    reach = {}
    flags = {1: 0, 3: 0}
    for i, origin in ev.at.items():
        groups = {}
        for k, b in enumerate(worlds):
            r = -b[origin]
            groups[r] = groups.get(r, 0) | (1 << k)
        if i in flags:
            flags[i] = groups.get(12, 0)
        for rank in range(1, 11):
            reach[i, rank] = sum(
                bits for r, bits in groups.items() if combat(rank, r) == 1
            )
    if flags[1] & flags[3] or flags[1] | flags[3] != (1 << DRAWS) - 1:
        raise ValueError("missing or duplicate flag")
    return reach, flags


@lru_cache(maxsize=8192)
def steps(board, i):
    return tuple(j for k, j in moves(board, 0) if k == i)


def pressure(board, reach, flags):
    """One surviving mover, no defensive replies. Keep the same path in every
    sample counted. Ties are settled by path length then square order. Other
    friendly pieces block the way and cannot stand in for a dead attacker.
    """
    empty = Route((), 0)
    results = []
    near = entrances(1) | entrances(3)
    for start, r in enumerate(board):
        if not 1 <= r <= 10 or start in BASES:
            continue
        # Only this mover is active. Every other friendly square is occupied.
        b = tuple(x if k == start or x <= 0 else 11 for k, x in enumerate(board))
        best = [empty] * DEPTH
        stack = [(b, (start,), (1 << DRAWS) - 1)]
        while stack:
            b, path, alive = stack.pop()
            i = path[-1]
            for j in steps(b, i):
                if j in path:
                    continue
                if j in flags:
                    count = (alive & flags[j]).bit_count()
                    if not count:
                        continue
                    candidate = Route((*path, j), count)
                    for idx in range(len(path) - 1, DEPTH):
                        prev = best[idx]
                        if (-count, len(candidate.path), candidate.path) < (
                            -prev.count,
                            len(prev.path),
                            prev.path,
                        ):
                            best[idx] = candidate
                    continue
                if j in BASES or len(path) == DEPTH:
                    continue
                if len(path) == DEPTH - 1 and j not in near:
                    continue
                ok = alive & reach[j, r] if b[j] < 0 else alive
                if ok:
                    stack.append((tuple(after(list(b), i, j)), (*path, j), ok))
        results.append(best)
    lead, backup = [], []
    for d in range(DEPTH):
        ranked = sorted(
            (a[d] for a in results), key=lambda x: (-x.count, len(x.path), x.path)
        )
        first, second = (ranked + [empty, empty])[:2]
        lead.append(first)
        backup.append(second)
    return Pressure(tuple(lead), tuple(backup))


def advance(m):
    i, j = m
    return j < 20 and j // 5 < i // 5


def front(q):
    return advance(q.old) and not advance(q.new)


def covers(v, q):
    return margin.certain(v, q.old) and not margin.certain(v, q.new)


def compare(v, q, worlds):
    check(v)
    if q.new == q.old or any(
        m not in v.actions or v.board[m[1]] for m in (q.old, q.new)
    ):
        raise ValueError("expected distinct legal quiet moves")
    reach, flags = masks(v, worlds)
    a, b = (pressure(after(list(v.board), *m), reach, flags) for m in (q.old, q.new))
    return Decision(a, b, front(q), covers(v, q))


@torch.no_grad()
def assess(base, v, q, *, seed=SEED):
    worlds = paired_reserve.sample(
        base.actor, base.base.nets, v, count=DRAWS, seed=seed
    )
    return compare(v, q, worlds)


class Player(margin.RescuePlayer):
    """Keep the base plan and the one-opportunity budget used in experiment 159."""

    def __init__(self, base, mode="support"):
        if mode not in MODES:
            raise ValueError("unknown tempo mode")
        super().__init__(base)
        self.mode = mode

    def select(self, v, q):
        if self.mode in ("front", "priority"):
            return not front(q) or (self.mode == "priority" and covers(v, q))
        return assess(self.base, v, q).rescue(self.mode)
