"""Prospective flag-defence audit. Freeze the 191 games before testing changes."""

import argparse
import json
from pathlib import Path
from random import Random

from junqi.envs.game import deal
from scripts import drill198, fresh198
from scripts.fresh198 import STYLES, fresh192, games, player


def openings():
    rng = Random(4501199)
    for i, left in enumerate(STYLES):
        for j, right in enumerate(STYLES):
            board = deal(rng, "test", left, right)
            for f in (0, 1):
                yield i * len(STYLES) + j, (left, right), board, f


def check(halves):
    fresh198.check(halves)
    for _, _, b, _ in fresh198.openings():
        if halves & fresh192.check.layout(b):
            raise ValueError("same formation as 198")
    for split in drill198.SEEDS:
        for _, b, _ in drill198.cases(split):
            if halves & fresh192.check.layout(b):
                raise ValueError("formation from an earlier drill")


def schedule():
    rows = list(openings())
    halves = {h for _, _, b, _ in rows for h in fresh192.check.layout(b)}
    if len(rows) != 72 or len(halves) != 72:
        raise ValueError("duplicate formation")
    check(halves)
    return rows


def run(job):
    block, styles, b, f = job
    line, y, *_ = games.verified(b, f, lambda: (player(), player()))
    return {
        "block": block,
        "styles": styles,
        "board": b,
        "first": f,
        "events": line,
        "score": y,
    }


def read(path):
    with path.open() as src:
        for i, (job, r) in enumerate(
            zip(schedule(), map(json.loads, src), strict=True), 1
        ):
            b, f, h = r["board"], r["first"], r["events"]
            if (
                job != (r["block"], tuple(r["styles"]), b, f)
                or games.ev.arena.result(b, f, h) != r["score"]
            ):
                raise ValueError("wrong opening or outcome")
            yield i, r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, schedule())
