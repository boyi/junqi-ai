"""Held-out controls. Freeze both physical seats before testing the interventions."""

import argparse
import json
from pathlib import Path

from scripts import fresh202, fresh203, fresh204
from scripts.fresh198 import fresh192, games, player

SEEDS = (4501205, 4502205)


def schedule():
    rows = []
    seen = set()
    for seed in SEEDS:
        for n, b, f in fresh202.schedule(seed):
            if f == 0:
                halves = fresh192.check.layout(b)
                if seen & halves:
                    raise ValueError("duplicate test formation")
                seen.update(halves)
            rows.append((len(rows) // 2, b, f))
    for seed in (fresh202.SEED, fresh203.SEED, fresh204.SEED):
        if any(seen & fresh192.check.layout(b) for _, b, _ in fresh202.openings(seed)):
            raise ValueError("previous evaluation opening")
    if len(seen) != 144 or len(rows) != 144:
        raise ValueError("incomplete schedule")
    return rows


def run(job):
    n, b, f = job
    h, y, *_ = games.verified(b, f, lambda: (player(), player()))
    return {"block": n, "first": f, "events": h, "score": y}


def read(path):
    with path.open() as src:
        for job, row in zip(schedule(), map(json.loads, src), strict=True):
            n, b, f = job
            h, y = row["events"], row["score"]
            if (row["block"], row["first"]) != (n, f) or games.ev.arena.result(
                b, f, h
            ) != y:
                raise ValueError("wrong pairing or score")
            for seat in (0, 1):
                yield fresh204.perspective(job, h, y, seat)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    todo = schedule()
    fresh204.validate(todo, args.archive)
    games.write(args.out, args.workers, run, todo)
