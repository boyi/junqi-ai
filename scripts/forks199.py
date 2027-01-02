"""Manual alternatives. Do not feed referee outcomes back into the move selector."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import forks198, fresh199
from scripts.fresh198 import games


def position(path, number, ply):
    rows = dict(fresh199.read(path))
    if number not in rows or not 1 <= ply <= len(rows[number]["events"]):
        raise ValueError("missing game or ply")
    r = rows[number]
    i = ply - 1
    seat = r["events"][i][0]
    b, f, h = games.orient(r["board"], r["first"], r["events"], seat)
    return b, f, h[:i], tuple(h[i][1:3])


def summary(pos, output):
    table = Counter()
    with output.open() as src:
        for job, r in zip(forks198.jobs(pos), map(json.loads, src), strict=True):
            b, f, h, old, move, depth = job
            line = h + r["tail"]
            if (
                tuple(r["move"]) != move
                or r["old"] != (move == old)
                or r["depth"] != depth
                or not r["tail"]
                or r["tail"][0][:3] != [0, *move]
                or len(line) != r["ply"]
                or games.ev.arena.result(b, f, line) != r["score"]
                or forks198.ending(b, f, line) != r["end"]
            ):
                raise ValueError("inconsistent branch")
            table[r["score"]] += 1
            print(move, r["depth"], r["score"], r["ply"], r["end"])
    print(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("number", type=int)
    p.add_argument("ply", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    pos = position(a.path, a.number, a.ply)
    if not a.summary:
        games.write(a.output, a.workers, forks198.run, forks198.jobs(pos))
    summary(pos, a.output)
