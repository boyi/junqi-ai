"""Compare the live model with the stored two-decision tree from the opening."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from time import process_time

import torch

from scripts import timing_pressure
from scripts import timing_report as report


@torch.no_grad()
def replay(item):
    (job, row), model, pressure = item
    g, i, _, r = job
    elapsed = []

    def choose(actor, c, prior):
        t = process_time()
        if pressure:
            decision = timing_pressure.choose(model, actor, c, prior)
        else:
            x = report.timing.features(actor, c)
            decision = model.accept("timing", x, prior)
        elapsed.append(round(1000 * (process_time() - t), 3))
        return decision

    h, y, plans, bits, _ = report.search.match(job, choose)
    expected = selection(job, row, model, pressure)
    if (
        bits.ljust(2, "0") != expected
        or h != report.data.path(r["events"], row, expected)
        or y != report.data.outcome(row, expected)
        or not plans
        or len(elapsed) != 2 * len(plans)
    ):
        raise ValueError("online policy disagrees with stored branch")
    for j, c in enumerate(plans):
        if len(c.root.history) != row["nodes"][bits[:j]]["at"]:
            raise ValueError("different decision time")
    return g, i, bits, y, len(h), elapsed


def selection(job, row, model, pressure):
    if not pressure:
        return model.decide("timing", row["nodes"])
    r = job[-1]
    return timing_pressure.decision(
        model, report.private_setup(r["board"], 0), r["first"], r["events"], row
    )


def run(fit, source, runs, known, limit, workers, pressure):
    report.arena.search.setup()
    model = report.rd.Policy.load(json.loads(fit.read_text())["model"])
    cases = (
        (p, model, pressure)
        for p in report.strong(runs, source, known)
        if p[1]["nodes"]
        and (not pressure or selection(*p, model, True) != selection(*p, model, False))
    )
    with ProcessPoolExecutor(workers, initializer=report.arena.search.setup) as pool:
        for out in pool.map(replay, islice(cases, limit)):
            print(*out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    report.search.pe.ev.inputs(p)
    p.add_argument("fit", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--known", action="store_true")
    p.add_argument(
        "--pressure",
        action="store_true",
        help="Replay only decisions changed by protecting an attack",
    )
    run(**vars(p.parse_args()))
