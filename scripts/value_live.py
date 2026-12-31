"""Require the live Q policy from the opening to reproduce the offline choice."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import process_time

import torch

from scripts import value_report as ev

report = ev.report
policy = lru_cache(maxsize=1)(ev.train.policy)


@torch.no_grad()
def replay(case):
    (job, row), weights = case
    g, i, _, r = job
    model = policy(weights)
    elapsed = []

    def choose(actor, c, prior):
        start = process_time()
        decision = model.choose(c)
        elapsed.append(round(1000 * (process_time() - start), 3))
        return decision

    h, y, plans, bits, _ = report.search.match(job, choose)
    pred = ev.estimates(job, row, {"tuned": model})
    expected = ev.select(pred, "tuned")
    if (
        not plans
        or bits.ljust(2, "0") != expected
        or h != ev.data.path(r["events"], row, expected)
        or y != ev.data.outcome(row, expected)
        or len(elapsed) != 2 * len(plans)
    ):
        raise ValueError("live trajectory disagrees with stored branches")
    for j, c in enumerate(plans):
        if len(c.root.history) != row["nodes"][bits[:j]]["at"]:
            raise ValueError("different decision time")
    return g, i, bits, y, len(h), elapsed


def run(weights, held, workers):
    report.arena.search.setup()
    items = report.strong([("137", held[0])], held[1])
    cases = [(pair, weights) for pair in items if pair[1]["nodes"]]
    with ProcessPoolExecutor(workers, initializer=report.arena.search.setup) as pool:
        for out in pool.map(replay, cases):
            print(*out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("--held", type=Path, nargs=2, required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
