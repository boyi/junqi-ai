"""Exploratory paired worlds for the three score-changing new attacks."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from scripts.branch_audit import unchanged
from scripts.fresh198 import games
from scripts.fresh202 import branch, openings
from scripts.report202 import reversal
from scripts.reverse201 import candidate

CASES = {(6, 0, 1), (18, 1, 0), (27, 0, 0)}


def jobs(path):
    seen = set()
    with path.open() as src:
        for (n, board, first), row in zip(
            openings(), map(json.loads, src), strict=True
        ):
            if (n, first) != (row["block"], row["first"]):
                raise ValueError("wrong match")
            for s, r in enumerate(row["choices"]):
                key = n + 1, first, s
                if key not in CASES:
                    continue
                seen.add(key)
                b, f, h = games.orient(board, first, row["events"], s)
                if reversal(b, f, h, r) != "attack":
                    raise ValueError("missing attack")
                k = r["ply"] - 1
                prefix = h[:k]
                v = reconstruct(private_setup(b, 0), 0, f, prefix)
                pair = tuple(tuple(line[0][1:3]) for line in (h[k:], r["tail"]))
                worlds = list(draws(v, 8, 202000 + n + 1))
                if len({tuple(x) for x in [b, *worlds]}) != 9:
                    raise ValueError("repeated world")
                for i, army in enumerate(worlds):
                    yield n + 1, i, army, f, prefix, v, pair
    if seen != CASES:
        raise ValueError("missing case")


def run(job):
    n, i, b, f, h, v, pair = job
    # Do not transplant plans based on a different army. Verify that even
    # with empty plans both proposed actions equal those in the original.
    for own, seat, first, raw in unchanged(v, b, f, h):
        a, z, reason = candidate().compare(own, seat, first, raw, None)
        if reason is None or (rotate(a[0], seat), rotate(z[0], seat)) != pair:
            raise ValueError("changed proposal")
    lines = []
    for move in pair:
        g = Game(b, f)
        for e in h:
            if g.step(tuple(e[1:3])) != e:
                raise ValueError("incorrect prefix")
        event = g.step(move)
        other, turn, prefix = games.orient(b, f, h + [event], 1)
        after, y = branch(other, turn, prefix, (None, None))
        tail = [event] + games.orient(other, turn, after, 1)[2]
        lines.append({"tail": tail, "score": 1 - y})
    return {"case": n, "world": i, "lines": lines}


def report(path, output):
    totals = Counter()
    with output.open() as src:
        for job, row in zip(jobs(path), map(json.loads, src), strict=True):
            n, i, b, f, h, _, pair = job
            if (n, i) != (row["case"], row["world"]):
                raise ValueError("incorrect pairing")
            for move, line in zip(pair, row["lines"], strict=True):
                tail = line["tail"]
                y = games.ev.arena.result(b, f, h + tail)
                if tuple(tail[0][1:3]) != move or y != line["score"]:
                    raise ValueError("incorrect continuation")
                totals[n, move] += y
                print(n, i, move, y, tail[0][3], tail[1][:4] if len(tail) > 1 else None)
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, jobs(a.control))
    report(a.control, a.output)
