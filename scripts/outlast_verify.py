"""Re-run the learned decision from the opening in both physical seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import outlast_rows as rows


def check(job):
    game, trial, example, weights = job
    for k in ("group", "game"):
        if not game[k] == trial[k] == example[k]:
            raise ValueError("wrong control")
    if "at" not in example:
        if "at" in trial:
            raise ValueError("missing decision")
        return (0, 0)
    t = example["at"]
    if t != trial["at"]:
        raise ValueError("wrong fork")
    gate = rows.value.Gate(rows.rival.model, weights)
    accept = rows.value.decide("learned", example["x"], weights)
    h = game["events"]
    target = h[:t] + trial["suffix"] if accept else h
    expected = trial["score"] if accept else game["score"]
    actual, y, plan, _ = rows.trial.replay(game["board"], game["first"], gate)
    if (
        actual != target
        or y != expected
        or not plan
        or plan[0][0] != t
        or (accept and json.loads(json.dumps(plan)) != trial["plan"])
        or (not accept and len(plan) != 1)
    ):
        raise ValueError("learned policy did not reproduce")
    return (1, int(accept))


def run(folder, weights, source, pairs, features, workers):
    coef = json.loads(weights.read_text())
    counts = [0, 0]
    with (
        source.open() as a,
        pairs.open() as b,
        features.open() as c,
        ProcessPoolExecutor(
            workers, initializer=rows.rival.setup, initargs=(folder,)
        ) as pool,
    ):
        jobs = (
            (*x, coef)
            for x in zip(*(map(json.loads, f) for f in (a, b, c)), strict=True)
        )
        for n, (offers, changes) in enumerate(pool.map(check, jobs), 1):
            counts[0] += offers
            counts[1] += changes
            if n % 32 == 0:
                print(n, counts, flush=True)
    if not counts[0]:
        raise ValueError("no replayed decisions")
    print("replayed, changed", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "weights", "source", "pairs", "features"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
