"""New controls for the engineer restriction chosen after seeing the main study."""

import argparse
import json
from pathlib import Path

from scripts import duel207, field207, fresh202, fresh203, fresh204, fresh205, fresh206
from scripts.fresh198 import fresh192, games

SEED = 4503207


def schedule():
    tasks = fresh202.schedule(SEED)
    used = {t for _, b, _ in field207.schedule() for t in fresh192.check.layout(b)}
    for seed in (
        fresh202.SEED,
        fresh203.SEED,
        fresh204.SEED,
        *fresh205.SEEDS,
        fresh206.SEED,
    ):
        for _, b, _ in fresh202.openings(seed):
            used.update(fresh192.check.layout(b))
    if any(used & fresh192.check.layout(b) for _, b, _ in tasks):
        raise ValueError("reused opening")
    return tasks


def run(item):
    job, directory = item
    control = fresh205.run(job)
    control["paired"] = [
        duel207.run(
            (
                fresh204.perspective(job, control["events"], control["score"], seat),
                directory,
                "gate",
            )
        )
        for seat in (0, 1)
    ]
    return control


def report(tasks, source, out):
    data = []
    with source.open() as stream, out.open("x") as target:
        for job, row in zip(tasks, map(json.loads, stream), strict=True):
            n, b, f = job
            h, y = row["events"], row["score"]
            if (n, f, y) != (
                row["block"],
                row["first"],
                games.ev.arena.result(b, f, h),
            ):
                raise ValueError("wrong control")
            for s, trial in zip((0, 1), row["paired"], strict=True):
                data.append(fresh204.perspective(job, h, y, s))
                print(json.dumps(trial, separators=(",", ":")), file=target)
    duel207.report(data, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("pairs", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = schedule()
    fresh204.validate(jobs, args.root)
    games.write(args.out, args.workers, run, [(job, args.directory) for job in jobs])
    report(jobs, args.out, args.pairs)
