"""Measure choice stability on the same forks. Neither choose a seed nor pool games."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import outcome_report as report
from scripts import outcome_search as runner

SEEDS = range(15001, 15005)


def run(source, pairs, folder, output, workers, group):
    jobs = (
        (item, s, False)
        for item in runner.audit.forks(source, pairs)
        if item[0][0] == group
        for s in SEEDS[1:]
    )
    with (
        output.open("x") as f,
        ProcessPoolExecutor(
            workers, initializer=runner.setup, initargs=(folder,)
        ) as pool,
    ):
        count = 0
        for count, r in enumerate(pool.map(runner.score, jobs), 1):
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
    if not count:
        raise ValueError("no positions")
    print("additional forecasts", count)


def compare(group, labels, first, rest):
    items = [r for r in report.read(labels) if r["group"] == group and "at" in r]
    default = (r for r in report.read(first) if r["group"] == group)
    other = iter(report.read(rest))
    scores = []
    for r, d in zip(items, default, strict=True):
        batch = [d] + [next(other, None) for _ in SEEDS[1:]]
        if not all(
            b and b["seed"] == s and report.same(r, b)
            for s, b in zip(SEEDS, batch, strict=True)
        ):
            raise ValueError("unexpected batch")
        scores.append([report.predictions(b) for b in batch])
    if not scores or next(other, None) is not None:
        raise ValueError("incomplete comparison")
    y = np.array([r["score"] - r["base"] for r in items])
    for name in scores[0][0]:
        g = np.array([[report.search.gain(b[name]) for b in row] for row in scores])
        use = g > report.search.value.MARGIN
        if name.endswith("direct") and not np.allclose(g, g[:, :1], atol=1e-6, rtol=0):
            raise ValueError("sampling changed direct value")
        pooled = g.mean(1) > report.search.value.MARGIN
        print(
            name,
            "flips",
            np.sum(np.any(use, axis=1) != np.all(use, axis=1)),
            "changes",
            use.sum(0),
            "diff",
            y @ use,
            "pooled",
            pooled.sum(),
            y @ pooled,
        )
        if name == report.PRIMARY:
            for r, v, delta in zip(items, g, y, strict=True):
                if delta:
                    print(r["game"], delta, v.round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("150", "151"))
    p.add_argument("labels", type=Path)
    p.add_argument("first", type=Path)
    p.add_argument("rest", type=Path)
    p.add_argument(
        "--generate", nargs=3, type=Path, metavar=("SOURCE", "PAIRS", "MODELS")
    )
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.generate:
        run(*a.generate, a.rest, a.workers, a.group)
    compare(a.group, a.labels, a.first, a.rest)
