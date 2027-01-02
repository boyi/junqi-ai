"""Post-hoc isolation of the second decision. Require an uncommitted first move."""

import argparse
import json
from pathlib import Path

from junqi.search import axis, rail_escape
from scripts import drill200
from scripts.paired200 import games, player
from scripts.save_worlds import Prefix


class FirstOnly:
    def __init__(self, n):
        self.start = n

    def step(self, own, s, f, h, pending):
        if len(h) == self.start:
            if pending is not None:
                raise ValueError("unexpected plan")
            m, post = axis.Player(player(), axis.right).step(own, s, f, h)
            if not rail_escape.free(post.inner):
                raise ValueError("cannot transform a live plan")
            # A free state has only two historical booleans. Keep both.
            return m, post.inner
        return player().step(own, s, f, h, pending)


def run(job):
    i, n, b, h = job

    def make():
        return Prefix(FirstOnly(len(h)), h, 0), Prefix(player(), h, 1)

    line, y, *_ = games.verified(b, 0, make)
    if line[: len(h)] != h:
        raise ValueError("unexpected prefix")
    return {"i": i, "name": n, "tail": line[len(h) :], "score": y}


def examples():
    for i, a, b, h, _ in drill200.jobs():
        if i in (4, 6):
            yield i, "engineer", a, h
            yield i, "officer", b, h


def report(source, drills):
    drill200.summary(drills)
    full = list(map(json.loads, drills.read_text().splitlines()))
    with source.open() as src:
        for (i, n, b, h), r in zip(examples(), map(json.loads, src), strict=True):
            q = full[i][n][1]
            if r["i"] != i or r["name"] != n or r["tail"][:2] != q["tail"][:2]:
                raise ValueError("different opening move or reply")
            drill200.verify(b, h, full[i]["moves"][1], r)
            k = next(
                (k for k, (a, t) in enumerate(zip(r["tail"], q["tail"])) if a != t),
                None,
            )
            if k is not None and k % 2:
                raise ValueError("opponent diverged before us")
            print(
                i + 1, n, r["score"], q["score"], None if k is None else len(h) + k + 1
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--drills", type=Path)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        games.write(a.output, 1, run, examples())
    if a.drills:
        report(a.output, a.drills)
    elif a.summary:
        p.error("need --drills for summary")
