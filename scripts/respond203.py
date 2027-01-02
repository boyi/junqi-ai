"""Offline audit from the other seat. Would accepting a sure exchange help?"""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.models.retaliation203 import eligible
from junqi.search.reclaim203 import ORDER, alternatives, select
from scripts import metrics202, score203
from scripts.branch_audit import unchanged
from scripts.fresh198 import games
from scripts.fresh202 import branch
from scripts.labels202 import label
from scripts.samples203 import actual


def cases(path, prior, counts):
    controls = metrics202.controls if prior else score203.controls
    for n, b, f, r in controls(path):
        line = r["events"]
        g = Game(b, f)
        for k, e in enumerate(line):
            if k >= 30 and e[3] == 1:
                s = e[0]
                view = reconstruct(private_setup(b, s), s, f, line[:k])
                m = rotate(e[1:3], s)
                if eligible(view, m):
                    board = g.get_global_state()[0]
                    truth = label(games.flip(board) if s else board, m)
                    if truth == 1:
                        other = 1 - s
                        a, t, h = games.orient(b, f, line, other)
                        v = reconstruct(private_setup(a, 0), 0, t, h[: k + 1])
                        old = tuple(h[k + 1][1:3])
                        table = alternatives(v)
                        best = min(table.values(), key=ORDER.index)
                        taken = actual(line, k) > 0
                        counts[best, taken] += 1
                        z = select(v, old)
                        if z is not None:
                            if taken:
                                raise ValueError("already took the piece")
                            yield (n + 1, f, other, k + 2), a, t, h, v, old, z, table[z]
            if g.step(tuple(e[1:3])) != e:
                raise ValueError("bad event")


def run(job):
    key, b, f, line, v, old, z, kind = job
    h = line[: len(v.history)]
    for army in draws(v, 2, 20380 + len(h)):
        for args in unchanged(v, army, f, h):
            if select(reconstruct(*args), old) != z:
                raise ValueError("hidden information changed response")
    lines = []
    for m in (old, z):
        g = Game(b, f)
        for e in h:
            if g.step(tuple(e[1:3])) != e:
                raise ValueError("bad prefix")
        event = g.step(m)
        if m == z and event[3] not in (1, 3):
            raise ValueError("not a sure capture or exchange")
        army, t, prefix = games.orient(b, f, h + [event], 1)
        # Deliberately drop both players' plans for both lines in this audit.
        follow, y = branch(army, t, prefix, (None, None))
        tail = [event] + games.orient(army, t, follow, 1)[2]
        if games.ev.arena.result(b, f, h + tail) != 1 - y:
            raise ValueError("score mismatch")
        lines.append({"tail": tail, "score": 1 - y})
    return {
        "key": key,
        "kind": kind,
        "lines": lines,
        "same": line == h + lines[0]["tail"],
    }


def report(path):
    counts = Counter()
    with path.open() as source:
        for r in map(json.loads, source):
            a, b = r["lines"]
            counts[r["kind"], "n"] += 1
            counts[r["kind"], "delta"] += b["score"] - a["score"]
            counts["reproduced"] += r["same"]
            print(
                r["key"],
                r["kind"],
                r["same"],
                *((x["tail"][0][:4], x["score"]) for x in (a, b)),
            )
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prior", action="store_true", help="Read a T202 control cohort")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    counts = Counter()
    jobs = list(cases(a.control, a.prior, counts))
    print(counts, len(jobs), flush=True)
    games.write(a.out, a.workers, run, jobs)
    report(a.out)
