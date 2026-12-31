"""Replay paired outcomes after committing to both estimates at a masked root."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain
from pathlib import Path

import torch

from junqi.search.outlook import MODES, OutlookPlayer
from junqi.search.response import decide
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts import response_trial
from scripts.after_rows import grouped
from scripts.hq_trial import scores
from scripts.recall_trial import report, verify


def setup(base, ranking, weights, value):
    torch.set_num_threads(1)
    response_trial.player = OutlookPlayer(base, ranking, weights, value)


def forecast(v, _):
    agent = response_trial.player
    old, q = decide(agent.actor, agent.rankers, agent.nets, v, False)
    return agent.forecast(v, old, q)


def contest(job, *, validate):
    # Regenerate first proposals, including vetoes, and verify both complete lines.
    rec = response_trial.contest(job, counterplay=True)
    _, row, _ = job
    for z in rec["roots"]:
        if "protected" not in z["modes"]:
            continue
        v = decision(row["pair"][z["first"]], z["t"])
        result = forecast(v, None)
        if result is None:
            raise ValueError("inconsistent proposal")
        if validate:
            verify(v, None, result, policy=forecast)
        delta, pairs = result
        z["delta"] = delta
        z["pairs"] = tuple(p._asdict() for p in pairs)
        z["modes"].extend(k for k in MODES if delta.prefer(k))
    return rec


def summarize(jobs, results):
    points = {k: [] for k in ("061", "protected", "strict", *MODES)}
    counts = {k: Counter() for k in points}
    for (n, row, _), rec in zip(jobs, results, strict=True):
        if rec["layout"] != n or rec["key"] != row["key"]:
            raise ValueError("wrong layout")
        for k, series in points.items():
            pts = scores(row, {"games": []}, k)
            for z in rec["roots"]:
                if "protected" not in z["modes"]:
                    continue
                ix = 2 * z["side"] + z["first"]
                pick = int(k in z["modes"])
                if pts[ix] != z["scores"][0]:
                    raise ValueError("wrong reference score")
                pts[ix] = z["scores"][pick]
                counts[k].update(
                    eligible=1,
                    changed=pick,
                    double=z["double"][pick],
                    new_double=int(z["double"][pick] and not z["double"][0]),
                )
            series.append(pts)
    for k, series in points.items():
        print(k, dict(counts[k]))
        if k != "061":
            report(points["061"], series, labels=("061", k))
    for k in ("protected", "strict", "direct"):
        report(points[k], points["blend"], labels=(k, "blend"))


def run(base, ranking, weights, value, sources, probes, output, workers, validate):
    jobs = [
        (n, row, rec)
        for (n, row), rec in zip(
            grouped(sources),
            chain.from_iterable(records(p) for p in probes),
            strict=True,
        )
    ]
    if not jobs:
        raise ValueError("empty trial")
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, ranking, weights, value)
    ) as pool:
        for rec in pool.map(partial(contest, validate=validate), jobs):
            append(output, [rec])
    summarize(jobs, records(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "ranking", "weights", "value", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--sources", nargs="+", type=Path, required=True)
    p.add_argument("--probes", nargs="+", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--validate",
        action="store_true",
        help="repeat all estimates with rotated, substituted armies",
    )
    run(**vars(p.parse_args()))
