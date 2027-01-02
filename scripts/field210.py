"""Two reserved six-by-six batches. Fix 191's games before trying either policy."""

import argparse
from pathlib import Path

from scripts import field208, field209, fresh202, fresh204, fresh205
from scripts.fresh198 import fresh192, games

SEEDS = (4501210, 4502210)


def schedule():
    rows = []
    halves = set()
    for seed in SEEDS:
        for _, b, f in fresh202.schedule(seed):
            if f == 0:
                keys = fresh192.check.layout(b)
                if halves & keys:
                    raise ValueError("duplicate test formation")
                halves.update(keys)
            rows.append((len(rows) // 2, b, f))
    if len(rows) != 144 or len(halves) != 144:
        raise ValueError("incomplete batches")
    for seed in (*field208.PREVIOUS, field208.SEED, field209.SEED):
        for _, b, _ in fresh202.openings(seed):
            if halves & fresh192.check.layout(b):
                raise ValueError("previous evaluation formation")
    return rows


def source(path, dev=False):
    tasks = fresh202.openings(field209.SEED) if dev else schedule()
    return field208.perspectives(path, tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    tasks = schedule()
    fresh204.validate(tasks, args.archive)
    games.write(args.out, args.workers, fresh205.run, tasks)
    print(len(list(field208.perspectives(args.out, tasks))), "checked views")
