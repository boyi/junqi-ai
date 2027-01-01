"""Balanced full-game controls, saved separately from any decisions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import outcome_games as games

prev = games.report.prev
HISTORY = games.GROUPS["history"] + ("151", "151b", "151c")
FRESH = ("152",)


def layouts():
    parts = []
    for groups in (games.GROUPS["train"], HISTORY, FRESH):
        layouts = {
            x for _, _, b, _ in prev.schedule(groups) for x in prev.check.layout(b)
        }
        if len(layouts) != 3 * sum(prev.SCHEDULE[g][1] for g in groups):
            raise ValueError("repeated half-board")
        parts.append(layouts)
    prev.check.separate(*parts)
    return list(map(len, parts))


def run(output, groups, workers):
    print("layouts", layouts(), flush=True)
    jobs = prev.schedule(groups)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=games.ev.web.setup) as pool,
    ):
        for i, row in enumerate(pool.map(games.match, jobs), 1):
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            if i % 16 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--previous", action="store_true")
    args = p.parse_args()
    run(args.output, ("151b", "151c") if args.previous else FRESH, args.workers)
