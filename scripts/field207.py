"""New controls in pairs with identical boards and swapped first movers."""

import argparse
import json
from pathlib import Path

from scripts import audit206, fresh202, fresh203, fresh204, fresh205, fresh206
from scripts.fresh198 import fresh192, games

SEEDS = (4501207, 4502207)


def development(root):
    yield from audit206.archived(root)
    for key, b, f, line, y in fresh206.read(root / "206" / "fresh"):
        yield (206, *key), b, f, line, y


def schedule():
    seen = {
        a
        for seed in (
            fresh202.SEED,
            fresh203.SEED,
            fresh204.SEED,
            *fresh205.SEEDS,
            fresh206.SEED,
        )
        for _, b, _ in fresh202.openings(seed)
        for a in fresh192.check.layout(b)
    }
    rows = []
    for seed in SEEDS:
        for _, b, first in fresh202.openings(seed):
            if first == 0:
                arms = fresh192.check.layout(b)
                if len(arms) != 2 or arms & seen:
                    raise ValueError("overlapping halves")
                seen.update(arms)
            rows.append((len(rows) // 2, b, first))
    return rows


def read(path):
    with path.open() as stream:
        for job, row in zip(schedule(), map(json.loads, stream), strict=True):
            n, b, f = job
            h, y = row["events"], row["score"]
            if (row["block"], row["first"]) != (n, f) or games.ev.arena.result(
                b, f, h
            ) != y:
                raise ValueError("different control")
            for s in (0, 1):
                yield fresh204.perspective(job, h, y, s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = schedule()
    for seed in SEEDS:
        fresh202.schedule(seed)
    fresh204.validate(tasks, args.root)
    arms = {a for _, b, _ in tasks for a in fresh192.check.layout(b)}
    if any(arms & fresh192.check.layout(b) for _, b, _, _, _ in development(args.root)):
        raise ValueError("previously used development layout")
    games.write(args.out, args.workers, fresh205.run, tasks)
    print(len(list(read(args.out))), "verified perspectives")
