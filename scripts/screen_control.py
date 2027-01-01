"""Materialise reference 140 games for offline replay, retaining group identifiers."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import active_eval as ev
from scripts.officer_search import inputs


def control(job):
    group, game, r, archive = job
    line, score = ev.baseline(r, archive)
    b, first = r["board"], r["first"]
    if ev.arena.result(b, first, line) != score:
        raise ValueError("invalid reference line")
    return {
        "group": group,
        "game": game,
        "board": b,
        "first": first,
        "events": line,
        "score": score,
    }


def run(output, archive, runs, workers):
    jobs = ev.data.jobs(archive, runs)
    seen = set()
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for row in pool.map(control, jobs):
            k = row["group"], row["game"]
            if k in seen:
                raise ValueError("duplicate game")
            seen.add(k)
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
    if not seen:
        raise ValueError("no reference games")
    print(len(seen))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    inputs(p)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
