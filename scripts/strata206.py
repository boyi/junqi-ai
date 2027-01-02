"""Enumerate the remaining mobile ranks in the 205 diagnostics, without peeking."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from junqi._engine import Game, coverage_status

from junqi.envs.game import BASES, rotate
from junqi.search import route_attack
from junqi.search import tempo205 as policy
from junqi.search.census206 import Census
from scripts import study205
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix

# Diagnostic interventions only. The player does not receive these examples.
CASES = {
    2: ([(5, 30), (23, 29), (30, 34), (6, 7)], [(34, 31), (34, 29)]),
    12: ([(5, 30), (23, 29), (30, 34), (2, 7)], [(34, 31), (34, 29)]),
    23: (
        [(5, 30), (23, 27), (7, 11), (27, 29), (30, 34), (0, 5)],
        [(11, 7), (34, 29), (34, 39), (11, 5)],
    ),
}


def example(n):
    key, b, f, h = list(study205.schedule())[44 + n]
    if key != ("check", n):
        raise ValueError("wrong prefix")
    g = Game(b, f)
    for e in h:
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("wrong public event")
    h = h + [g.step(m) for m in CASES[n][0]]
    return b, f, h, study205.view(b, f, h)


def strata(n):
    _b, f, h, v = example(n)
    ranks = route_attack.masks(v)
    cells = tuple(
        i for i, r in enumerate(ranks) if i not in BASES and r & route_attack.MOBILE
    )
    if len(cells) != 2 or any(
        r.bit_count() > 1 and i not in cells for i, r in enumerate(ranks)
    ):
        raise ValueError("not all live ranks covered")
    return Census(v, cells), f, h


def jobs():
    rng = Random(4507206)
    for n in CASES:
        c, f, h = strata(n)
        for pair, amount in c.counts.items():
            for draw, index in enumerate(rng.sample(range(amount), 2)):
                b = c.army(pair, index)
                if len(list(unchanged(c.view, b, f, h))) != 2:
                    raise ValueError("missing seat")
                yield (n, *pair, draw), amount, b, f, h


class Choice:
    def __init__(self, move, at, depth):
        self.base = policy.Player(player())
        self.move = move
        self.at = at
        self.depth = depth

    def step(self, own, seat, f, h, pending):
        if len(h) != self.at:
            return self.base.step(own, seat, f, h, pending)
        v = policy.reconstruct(own, seat, f, h)
        d = policy.Defence(v)
        if self.depth:
            if (
                coverage_status(v.board, d.masks, v.quiet, self.move, self.depth, 65000)
                is not True
            ):
                raise ValueError("unproved cover")
            pending = policy.four.Cover(policy.State(), v, self.move, self.depth - 1)
        return rotate(self.move, seat), pending


def run(job):
    key, amount, b, f, h = job
    n = key[0]
    results = []
    choices = CASES[n][1]
    for move in choices:
        depth = (3 if n == 23 else 2) if move != choices[-1] else 0

        def make(move=move, depth=depth):
            return Prefix(Choice(move, len(h), depth), h, 0), Prefix(player(), h, 1)

        line, y, *_ = games.verified(b, f, make)
        if line[: len(h)] != h or tuple(line[len(h)][1:3]) != move:
            raise ValueError("wrong replay")
        results.append({"score": y, "end": ending(b, f, line), "tail": line[len(h) :]})
    return {"key": key, "weight": amount, "results": results}


def report(path):
    table = {n: [] for n in CASES}
    with path.open() as stream:
        for (key, w, b, f, h), row in zip(jobs(), map(json.loads, stream), strict=True):
            n = key[0]
            if row["key"] != list(key) or w != row["weight"]:
                raise ValueError("wrong stratum")
            for m, r in zip(CASES[n][1], row["results"], strict=True):
                line = h + r["tail"]
                if (
                    tuple(r["tail"][0][1:3]) != m
                    or games.ev.arena.result(b, f, line) != r["score"]
                    or ending(b, f, line) != r["end"]
                ):
                    raise ValueError("wrong branch")
            table[n].append(row)
    for n, group in table.items():
        total = sum(r["weight"] for r in group)
        print(n, len(group), total // 2)
        for i, m in enumerate(CASES[n][1]):
            y = [r["results"][i]["score"] for r in group]
            mass = sum(score * r["weight"] for r, score in zip(group, y, strict=True))
            print(
                m,
                Counter(y),
                mass / total,
                sum(a != b for a, b in zip(y[::2], y[1::2], strict=True)),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if not args.report:
        games.write(args.out, args.workers, run, list(jobs()))
    report(args.out)
