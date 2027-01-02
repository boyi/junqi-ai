"""Test all legal alternatives before the commander trade in compatible army 7."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.search import blockade, intercept
from junqi.search.rescue import Defence
from scripts import armies203
from scripts.fresh198 import games
from scripts.fresh202 import branch
from scripts.last192 import ending


def situation(path, ply):
    i, b, f, h, _ = list(armies203.jobs())[7]
    row = json.loads(path.read_text().splitlines()[i])
    r = row["lines"][1]
    line = h + r["tail"]
    if (
        row["world"] != i
        or line[105][:3] != [0, 51, 54]
        or line[119][:3] != [0, 46, 52]
        or games.ev.arena.result(b, f, line) != r["score"]
        or r["score"] != 0
        or ending(b, f, line) != "blocked"
    ):
        raise ValueError("different case")
    if ply not in range(108, 121, 2):
        raise ValueError("wrong ply")
    prefix = line[: ply - 1]
    v = reconstruct(private_setup(b, 0), 0, f, prefix)
    return b, f, prefix, v


def jobs(path, ply=120):
    b, f, h, v = situation(path, ply)
    d = Defence(v)
    for m in v.actions:
        yield (
            b,
            f,
            h,
            m,
            blockade.analyze(v, m).can_lose,
            bool(intercept.holds(d, [m], 2)),
        )


def run(job):
    b, f, h, m, _, _ = job
    g = Game(b, f)
    for e in h:
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("bad prefix")
    event = g.step(m)
    army, t, raw = games.orient(b, f, h + [event], 1)
    tail, y = branch(army, t, raw, (None, None))
    return {"tail": [event] + games.orient(army, t, tail, 1)[2], "score": 1 - y}


def report(source, out, ply=120):
    totals = Counter()
    with out.open() as src:
        for job, r in zip(jobs(source, ply), map(json.loads, src), strict=True):
            b, f, h, m, losable, safe = job
            line = h + r["tail"]
            if (
                tuple(line[len(h)][1:3]) != m
                or games.ev.arena.result(b, f, line) != r["score"]
            ):
                raise ValueError("different result")
            print(m, losable, safe, r["score"], len(line), ending(b, f, line))
            totals[losable, safe, r["score"]] += 1
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--ply", type=int, default=120)
    a = p.parse_args()
    games.write(a.out, a.workers, run, jobs(a.source, a.ply))
    report(a.source, a.out, a.ply)
