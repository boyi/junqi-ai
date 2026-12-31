"""Recheck the decisions and their promised horizons on the realized lines."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import private_setup
from scripts import exits_check as check
from scripts import exits_eval as trial

report = trial.report
reserve = trial.reserve
policy = reserve.p
modes = ("base", "escape", "strict", "flex")


def records(runs, source):
    with source.open() as f:
        for (g, i, version, r), row in zip(
            trial.ev.jobs(runs), map(json.loads, f), strict=True
        ):
            if (g, i, version, r["score"]) != (
                row["group"],
                row["game"],
                "119",
                row["base"],
            ) or ("strict" in row) != ("flex" in row):
                raise ValueError("mismatched record")
            yield r, row


def earlier(r, row, key):
    if key == "base":
        return None
    return row.get(key) or row["escape"]


def verify(actor, r, item, h, mode, cache):
    own, first = private_setup(r["board"], 0), r["first"]
    counts = Counter()
    times = []
    due = 0
    prev = -1
    for node in item["actions"]:
        t = node["at"]
        old = tuple(node["old"])
        move = tuple(node["move"])
        v = report.observe(own, first, h[:t])
        if (
            t <= prev
            or h[t][:3] != [0, *move]
            or node.get("depth", 0) != due
            or (due and t != prev + 2)
        ):
            raise ValueError("broken follow-up")
        response = h[t + 1] if t + 1 < len(h) else None
        chosen = policy.finish(actor, v, old, due) if due else old
        if "replaced" in node:
            plan = reserve.propose(actor, v, chosen, prev >= 0)
            if not plan or (not plan.strict() and mode == "strict"):
                raise ValueError("invalid replacement")
            expected = json.loads(json.dumps(trial.describe(plan)))
            if any(node[k] != x for k, x in expected.items()):
                raise ValueError("changed proposal")
            if plan not in cache:
                counts.update(check.table(v, chosen))
                counts.update(check.table(v, move))
                extra, durations = check.blind(actor, plan, prev >= 0)
                counts.update(extra)
                times.extend(durations)
                cache.add(plan)
            counts["strict" if plan.strict() else "flex"] += 1
            counts["gaps_before"] += plan.before.cost()[0]
            counts["gaps_after"] += plan.after.cost()[0]
            counts["narrow_before"] += plan.before.narrow
            counts["narrow_after"] += plan.after.narrow
            due = plan.remaining(response) if response else 0
        elif due:
            if move != chosen:
                raise ValueError("incorrect continuation")
            due -= 1
        elif node.get("escape"):
            if prev < 0 or policy.escape(v, old) != move:
                raise ValueError("incorrect escape")
        else:
            plan = policy.propose(actor, v, old, prefer_safe=True)
            if not plan or node != json.loads(json.dumps(trial.ev.describe(plan))):
                raise ValueError("incorrect interception")
            due = plan.remaining(response) if response else 0
        if item["score"] == 0 and len(h) <= t + 2 * (1 + due):
            raise ValueError("loss inside guarantee")
        prev = t
    if due and prev + 2 < len(h):
        raise ValueError("missing follow-up")
    return counts, times


@torch.no_grad()
def compare(pair):
    r, row = pair
    actor = trial.ev.pe.controller("119").actor
    base = report.line(r, row["escape"])
    results = {}
    times = []
    cache = set()
    for k in modes:
        item = earlier(r, row, k)
        h = report.line(r, item)
        y = item["score"] if item else r["score"]
        c = Counter(changed=int(h != base), from119=int(h != r["events"]))
        c[
            "win"
            if y == 1
            else "draw"
            if y
            else "lost_flag"
            if h[-1][3] == 4
            else "blocked"
        ] += 1
        if item:
            counts, durations = verify(actor, r, item, h, k, cache)
            c.update(counts)
            times.extend(durations)
        if k in ("strict", "flex") and row.get(k):
            z = next(a for a in item["actions"] if "replaced" in a)
            t = z["at"]
            if (
                h[:t] != base[:t]
                or z["replaced"] != base[t][1:3]
                or z["move"] == z["replaced"]
            ):
                raise ValueError("invalid divergence")
        results[k] = (y, c)
    return row["group"], row["game"], results, times


def layout(runs):
    scores = {"web": [], "p4": []}
    for _, _, version, r in trial.ev.jobs(runs):
        if version != "119":
            raise ValueError("expected a 119 control")
        scores[r["name"]].append(r["score"])
    for k, values in scores.items():
        print(k, Counter(values), float(np.mean(values)))
    print("p4 minus web", report.summary(scores["p4"], scores["web"], 2))


def run(source, runs, workers):
    trial.arena.search.setup()
    layout(runs)
    totals = {k: Counter() for k in modes}
    scores = {k: [] for k in modes}
    times = []
    with ProcessPoolExecutor(workers, initializer=trial.arena.search.setup) as pool:
        for g, i, out, durations in pool.map(compare, records(runs, source)):
            for k, (y, c) in out.items():
                totals[k].update(c)
                scores[k].append(y)
            times.extend(durations)
            if any(out[k][1]["changed"] for k in modes[2:]):
                print(g, i, [x[0] for x in out.values()], len(durations), flush=True)
    for k in modes:
        print(
            k,
            dict(totals[k]),
            report.summary(scores[k], scores["escape"], 4),
            report.summary(scores[k], scores["base"], 4),
        )
    if times:
        print("activation ms", np.quantile(times, [0.5, 0.95, 1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2, required=True)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
