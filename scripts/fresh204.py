"""An untouched schedule and paired 191/203 lines. No access to outcome at selection."""

import argparse
import json
from pathlib import Path

from scripts import first203, fresh202, fresh203, samples203
from scripts.fresh198 import fresh192, games, player

SEED = 4501204


def schedule():
    rows = fresh202.schedule(SEED)
    halves = {key for _, b, _ in rows for key in fresh192.check.layout(b)}
    for series in (fresh202.openings(), fresh203.openings()):
        if any(halves & fresh192.check.layout(b) for _, b, _ in series):
            raise ValueError("previous evaluation opening")
    return rows


def validate(rows, root):
    halves = {key for _, b, _ in rows for key in fresh192.check.layout(b)}
    for _, b, _, _ in samples203.references(root):
        if halves & fresh192.check.layout(b):
            raise ValueError("layout in training archive")


def perspective(job, h, y, seat):
    n, b, f = job
    return (
        (n + 1, f, seat),
        *games.orient(b, f, h, seat),
        1 - y if seat else y,
    )


def run(job):
    n, b, f = job
    h, y, *_ = games.verified(b, f, lambda: (player(), player()))
    forks = [first203.run(perspective(job, h, y, s)) for s in (0, 1)]
    return {"block": n, "first": f, "events": h, "score": y, "forks": forks}


def read(path):
    with path.open() as src:
        for job, r in zip(schedule(), map(json.loads, src), strict=True):
            n, b, f = job
            h, y = r["events"], r["score"]
            if (n, f) != (r["block"], r["first"]) or games.ev.arena.result(
                b, f, h
            ) != y:
                raise ValueError("wrong control")
            for s, q in zip((0, 1), r["forks"], strict=True):
                yield perspective(job, h, y, s), q


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    todo = schedule()
    validate(todo, args.archive)
    games.write(args.output, args.workers, run, todo)
