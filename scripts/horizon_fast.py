"""Check the compact alternative against the full diagnostic on the same draws."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from junqi.envs.game import reconstruct
from junqi.search import outlast, rescue_check
from scripts import horizon_eval as ev
from scripts import horizon_report as report


@torch.no_grad()
def decide(item):
    key, own, f, h, old = item
    base = ev.runner.ev.web.player
    v = reconstruct(own, 0, f, h)
    q = outlast.propose(base.actor, v, old)
    gate = rescue_check.Direct(base.base.nets, ev.runner.models["3"])
    start = perf_counter()
    use = gate(base.actor, v, q)
    return key, len(h), use, round(1000 * (perf_counter() - start), 1)


def run(source, folder, output, workers):
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=ev.runner.setup, initargs=(folder,)
        ) as pool,
    ):
        for n, row in enumerate(pool.map(decide, ev.forks(source)), 1):
            print(json.dumps(row), file=out, flush=True)
            if n % 16 == 0:
                print(n, flush=True)


def check(source, folder, output, forecasts):
    torch.set_num_threads(1)
    models = rescue_check.settle.value.restore(folder / "3.pt")
    items = ((g, r) for g, r in ev.rows(source) if "at" in r)
    elapsed = []
    for (g, r), z, (key, t, use, ms) in zip(
        items, report.read(forecasts), report.read(output), strict=True
    ):
        report.validate(r, z, rescue_check.settle.search.SEED)
        if (
            key != [r["group"], r["game"]]
            or t != r["at"]
            or use != report.selections(z, report.direct(g, r, models))["direct_check"]
        ):
            raise ValueError("changed direct policy")
        elapsed.append(ms)
    print("matched forks", len(elapsed), "ms", np.quantile(elapsed, [0.5, 0.95]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "folder", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    if a.check:
        check(a.source, a.folder, a.output, a.check)
    else:
        run(a.source, a.folder, a.output, a.workers)
