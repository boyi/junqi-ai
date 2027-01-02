"""Diagnostic forks of certified escapes, with a fixed public follow-up duty."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import axis, axis_defence
from junqi.search.advance140 import State
from junqi.search.reflection import action, flip, reflected
from scripts import paired200
from scripts.paired200 import games, player
from scripts.save_worlds import Prefix


def jobs(source, edits):
    with edits.open() as src:
        for (key, b, r), q in zip(
            paired200.read(source), map(json.loads, src), strict=True
        ):
            if q["key"] != list(key):
                raise ValueError("wrong control")
            if not q["changes"]:
                continue
            _, f, t = key
            ply, depth = q["changes"][0]
            h = r["events"][: ply - 1]
            old = tuple(r["events"][ply - 1][1:3])
            v = reconstruct(
                private_setup(flip(b) if t else b, 0), 0, f, reflected(h) if t else h
            )
            _, d, safe = axis_defence.options(v, action(old) if t else old)
            if d != depth:
                raise ValueError("different horizon")
            for m in sorted(safe):
                yield key, b, h, depth, m


class Start:
    def __init__(self, n, move, depth):
        self.at, self.move, self.depth = n, move, depth

    def step(self, own, s, f, h, pending):
        if len(h) != self.at:
            return player().step(own, s, f, h, pending)
        if pending is not None or s != 0:
            raise ValueError("expected fresh canonical decision")
        v = reconstruct(own, s, f, h)
        return self.move, axis_defence.Cover(State(), v, self.move, self.depth - 1)


def run(job):
    key, b, h, d, m = job
    _, f, t = key

    def make():
        p = axis.Player(Start(len(h), m, d), axis.opposite if t else axis.native)
        return Prefix(p, h, 0), Prefix(player(), h, 1)

    line, z, *_ = games.verified(b, f, make)
    if line[: len(h)] != h:
        raise ValueError("different opening")
    return {
        "key": key,
        "move": action(m) if t else m,
        "score": z,
        "tail": line[len(h) :],
    }


def report(source, edits, output):
    c = Counter()
    with output.open() as src:
        for (key, b, h, d, m), r in zip(
            jobs(source, edits), map(json.loads, src), strict=True
        ):
            _, f, t = key
            a = action(m) if t else m
            tail = r["tail"]
            if (
                r["key"] != list(key)
                or tuple(r["move"]) != a
                or not tail
                or tail[0][:3] != [0, *a]
                or games.ev.arena.result(b, f, h + tail) != r["score"]
                or (r["score"] == 0 and len(tail) <= 2 * d)
            ):
                raise ValueError("incorrect fork")
            c[key, r["score"]] += 1
            print(key, a, r["score"], len(h) + len(tail))
    print(c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "edits", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if not a.summary:
        games.write(a.output, a.workers, run, jobs(a.source, a.edits))
    report(a.source, a.edits, a.output)
