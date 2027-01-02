"""Post-hoc controlled continuations on three public prefixes, eight armies per case."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from junqi._engine import Game

from junqi.envs.game import deal, private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import axis
from scripts import fresh201, paired200
from scripts.branch_audit import unchanged
from scripts.fresh198 import STYLES, games, player
from scripts.reverse201 import candidate
from scripts.save_worlds import Prefix

TESTS = Path(__file__).resolve().parents[1] / "tests"


def cases():
    prefixes = json.loads((TESTS / "matched201.json").read_text())
    prefixes.append(json.loads((TESTS / "consensus201.json").read_text()))
    spec = (
        (fresh201.SEED, 2, 0, (14, 9), (25, 20)),
        (fresh201.SEED, 8, 0, (54, 14), (54, 9)),
        (paired200.SEED, 26, 1, (24, 14), (24, 9)),
    )
    for (seed, n, f, old, new), h in zip(spec, prefixes, strict=True):
        rng = Random(seed)
        board = [deal(rng, "test", x, y) for x in STYLES for y in STYLES][n - 1]
        own = private_setup(board, 0)
        v = reconstruct(own, 0, f, h)
        select = axis.opposite if n == 26 else axis.native
        yield n, f, h, v, select, (old, new)


def jobs():
    for n, f, h, v, _, pair in cases():
        seen = set()
        for i, b in enumerate(draws(v, 8, 20100 + n)):
            seen.add(tuple(b))
            for m in pair:
                yield n, i, b, f, h, m
        if len(seen) != 8:
            raise ValueError("duplicate world")


def run(job):
    n, i, b, f, h, m = job
    _, _, _, v, select, pair = next(case for case in cases() if case[0] == n)
    baseline = axis.Player(player(), select)
    contender = axis.Player(candidate(), select)
    for own, seat, first, raw in unchanged(v, b, f, h):
        acts = tuple(
            rotate(p.step(own, seat, first, raw)[0], seat)
            for p in (baseline, contender)
        )
        if acts != pair:
            raise ValueError("cold decision did not reproduce the pair")
    g = Game(b, f)
    for event in h:
        if g.step(tuple(event[1:3])) != event:
            raise ValueError("prefix mismatch")
    prefix = h + [g.step(m)]

    def make():
        return Prefix(baseline, prefix, 0), Prefix(player(), prefix, 1)

    line, y, *_ = games.verified(b, f, make)
    if line[: len(prefix)] != prefix:
        raise ValueError("forced action not played")
    return {"case": n, "world": i, "move": m, "score": y, "tail": line[len(h) :]}


def report(path):
    scores = Counter()
    with path.open() as src:
        for job, row in zip(jobs(), map(json.loads, src), strict=True):
            n, i, b, f, h, m = job
            if (
                (n, i, list(m)) != (row["case"], row["world"], row["move"])
                or row["tail"][0][1:3] != list(m)
                or games.ev.arena.result(b, f, h + row["tail"]) != row["score"]
            ):
                raise ValueError("incorrect continuation")
            scores[n, m] += row["score"]
            print(n, i, m, row["score"], row["tail"][0][3], len(h) + len(row["tail"]))
    print(scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, jobs())
    report(a.output)
