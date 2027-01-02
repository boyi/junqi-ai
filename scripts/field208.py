"""Generate a disjoint set of 191 controls. Only the referee reads layouts."""

import argparse
import json
from pathlib import Path

from scripts import fresh202, fresh203, fresh204, fresh205, fresh206
from scripts.fresh198 import fresh192, games

SEED = 4501208
PREVIOUS = (
    fresh202.SEED,
    fresh203.SEED,
    fresh204.SEED,
    *fresh205.SEEDS,
    fresh206.SEED,
    4501207,
    4502207,
    4503207,
)


def schedule():
    tasks = fresh202.schedule(SEED)
    halves = {key for _, b, _ in tasks for key in fresh192.check.layout(b)}
    for seed in PREVIOUS:
        for _, b, _ in fresh202.openings(seed):
            if halves & fresh192.check.layout(b):
                raise ValueError("reused evaluation opening")
    return tasks


def perspectives(path, tasks):
    with path.open() as stream:
        for job, r in zip(tasks, map(json.loads, stream), strict=True):
            n, b, f = job
            h, y = r["events"], r["score"]
            if (n, f, y) != (r["block"], r["first"], games.ev.arena.result(b, f, h)):
                raise ValueError("incorrect reference")
            for side in (0, 1):
                yield fresh204.perspective(job, h, y, side)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    tasks = schedule()
    fresh204.validate(tasks, args.archive)
    games.write(args.out, args.workers, fresh205.run, tasks)
    print(len(list(perspectives(args.out, tasks))), "verified seats")
