"""Move the branch point back before the final exchange in board 26."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.search import axis, intercept
from junqi.search.rescue import Defence
from scripts import paired200
from scripts.last192 import ending
from scripts.paired200 import games, player
from scripts.save_worlds import Prefix


def jobs(source):
    rows = list(paired200.read(source))
    ((b, r),) = [(b, r) for key, b, r in rows if key == (25, 1, True)]
    for n in (70, 66, 64):
        h = r["events"][: n - 1]
        v = reconstruct(private_setup(b, 0), 0, 1, h)
        d = Defence(v)
        for m in v.actions:
            depth = max((k for k in (1, 2, 3) if intercept.holds(d, [m], k)), default=0)
            yield n, b, h, m, depth


def run(job):
    n, b, h, m, depth = job
    g = Game(b, 1)
    for e in h:
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("wrong prefix")
    prefix = h + [g.step(m)]

    # Keep the actual two internal directions, without inventing prior plans.
    def make():
        return Prefix(axis.Player(player(), axis.opposite), prefix, 0), Prefix(
            player(), prefix, 1
        )

    line, y, *_ = games.verified(b, 1, make)
    if line[:n] != prefix:
        raise ValueError("different branch")
    return {
        "n": n,
        "m": m,
        "tail": line[n - 1 :],
        "score": y,
        "ply": len(line),
        "end": ending(b, 1, line),
        "depth": depth,
    }


def report(source, output):
    c = Counter()
    with output.open() as src:
        for (n, b, h, m, d), r in zip(jobs(source), map(json.loads, src), strict=True):
            line = h + r["tail"]
            if (
                r["n"] != n
                or r["m"] != list(m)
                or not r["tail"]
                or r["tail"][0][:3] != [0, *m]
                or r["ply"] != len(line)
                or r["end"] != ending(b, 1, line)
                or r["depth"] != d
                or r["score"] != games.ev.arena.result(b, 1, line)
            ):
                raise ValueError("incorrect alternative")
            c[n, r["score"]] += 1
            if r["score"]:
                print(n, m, r["score"], r["ply"], d)
    print(c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        games.write(a.output, a.workers, run, jobs(a.source))
    report(a.source, a.output)
