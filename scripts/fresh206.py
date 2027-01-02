"""Independent paired controls. Only the referee sees both starting armies."""

import argparse
import json
from pathlib import Path

from scripts import fresh202, fresh203, fresh204, fresh205
from scripts.fresh198 import fresh192, games

SEED = 4501206


def schedule():
    rows = fresh202.schedule(SEED)
    seen = {key for _, b, _ in fresh205.schedule() for key in fresh192.check.layout(b)}
    for seed in (fresh202.SEED, fresh203.SEED, fresh204.SEED):
        for _, b, _ in fresh202.openings(seed):
            seen.update(fresh192.check.layout(b))
    if any(seen & fresh192.check.layout(b) for _, b, _ in rows):
        raise ValueError("reused evaluation formation")
    return rows


def read(path):
    with path.open() as stream:
        for job, row in zip(schedule(), map(json.loads, stream), strict=True):
            n, b, f = job
            h, y = row["events"], row["score"]
            if (row["block"], row["first"]) != (n, f) or games.ev.arena.result(
                b, f, h
            ) != y:
                raise ValueError("wrong control or score")
            for seat in (0, 1):
                yield fresh204.perspective(job, h, y, seat)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = schedule()
    fresh204.validate(jobs, args.root)
    games.write(args.out, args.workers, fresh205.run, jobs)
    print(len(list(read(args.out))), "perspectives")
