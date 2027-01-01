"""Verify lazy risk evaluation against every complete paired forecast."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from junqi.envs.game import reconstruct
from junqi.search import outlast, paired_frontier
from junqi.search import paired_reserve as sim
from scripts import paired_reserve_draws as audit
from scripts import paired_reserve_report as report
from scripts.replan_eval import summary


def evaluate(job):
    key, own, first, h, old = job
    v = reconstruct(own, 0, first, h)
    base = audit.ev.web.player
    q = outlast.propose(base.actor, v, old)
    if not q:
        raise ValueError("missing decision")
    start = perf_counter()
    use, n = paired_frontier.forecast(base.actor, base.base.nets, v, q)
    return key, len(h), use, n, round(1000 * (perf_counter() - start), 2)


def run(source, pairs, output, workers):
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=audit.ev.web.setup) as pool,
    ):
        for result in pool.map(evaluate, audit.forks(source, pairs)):
            print(json.dumps(result), file=f, flush=True)


def check(rows, forecasts):
    stream = iter(forecasts)
    before, after = [], []
    count = visited = saved = 0
    for r in rows:
        before.append(r["base"])
        if "at" not in r:
            after.append(r["base"])
            continue
        key, t, use, n, _ = next(stream)
        expected = paired_frontier.majority(w[2] for w in r["sims"]["searched"])
        if (
            (tuple(key), t) != ((r["group"], r["game"]), r["at"])
            or (use, n) != expected
            or use != (r["searched"][3] >= 0.5)
        ):
            raise ValueError("incorrect early exit")
        count += int(use)
        saved += int(use and r["depleted"])
        visited += n
        after.append(r["score"] if use else r["base"])
    if next(stream, None) is not None:
        raise ValueError("unexpected forecast")
    print(
        "changes, saved, draws",
        count,
        saved,
        visited,
        "of",
        sim.COUNT * len(forecasts),
        "score",
        report.prev.record(np.array(after)),
        summary(after, before, 4),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "pairs", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
