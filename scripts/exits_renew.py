"""Post-hoc alternative. Enter strict play only by extending a live promise."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from scripts import exits_report as stats

trial = stats.trial
report = stats.report


def first(item):
    return next(a for a in item["actions"] if "replaced" in a)


@torch.no_grad()
def evaluate(pair, early=False):
    r, z = pair
    h = report.line(r, z["escape"])
    strict = z.get("strict")
    if not strict:
        return None, "same", {}
    old = report.line(r, strict)
    node = first(strict)
    t = node["at"]
    if old[:t] != h[:t] or h[t][1:3] != node["replaced"]:
        raise ValueError("changed first intervention")
    # Until strict's first intervention, the stricter rule must agree.
    # After an accepted first intervention both use the same policy.
    if "depth" in node and (early or node["after"][0] == 0):
        return strict, "strict", {}
    actor = trial.ev.pe.controller("119").actor
    own = private_setup(r["board"], 0)
    base = z["escape"]
    for a in base["actions"] if base else ():
        if "depth" not in a or a["at"] <= t:
            continue
        v = report.observe(own, r["first"], h[: a["at"]])
        p = stats.reserve.propose(actor, v, tuple(a["move"]), True)
        if p and p.strict() and (early or not p.after.gaps):
            item, _ = trial.play(r, h, a["at"], False, renew=True, early=early)
            if not item:
                break
            result = json.loads(json.dumps(item))
            start = first(result)
            if "depth" not in start or (not early and start["after"][0]):
                raise ValueError("invalid renewal")
            counts, _ = stats.verify(
                actor, r, result, report.line(r, result), "strict", set()
            )
            return result, "replay", dict(counts)
    return None, "same", {}


def run(source, output, runs, workers, early=False):
    key = "early" if early else "renew"
    trial.arena.search.setup()
    scores = []
    base = []
    old = []
    totals = Counter()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=trial.arena.search.setup) as pool,
    ):
        data = list(stats.records(runs, source))
        for (r, z), (item, kind, extra) in zip(
            data, pool.map(partial(evaluate, early=early), data), strict=True
        ):
            totals["line_" + kind] += 1
            totals.update(extra)
            old.append(z["base"])
            base.append(z["escape"]["score"] if z["escape"] else z["base"])
            scores.append(item["score"] if item else base[-1])
            if item or z.get("strict"):
                print(z["group"], z["game"], kind, base[-1], scores[-1], flush=True)
            print(
                json.dumps({**z, key: item}, separators=(",", ":")),
                file=f,
                flush=True,
            )
    print(
        dict(totals),
        Counter(scores),
        report.summary(scores, base, 4),
        report.summary(scores, old, 4),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--early",
        action="store_true",
        help="allow partial reductions during a pending defence",
    )
    run(**vars(p.parse_args()))
