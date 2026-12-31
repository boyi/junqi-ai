"""Check decisions against public histories again before aggregating paired games."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import route_attack as route
from scripts import return_audit, terminal_finish
from scripts import route_eval as ev

arena = ev.arena


def line(r, d):
    return r["events"][: d["at"]] + d["suffix"] if "at" in d else r["events"]


def verify_path(own, first, h, plan):
    t = len(plan.root.history)
    if len(h) > t + 2 * plan.depth - 1 or len(h) <= t:
        raise ValueError("attack length outside proof")
    for k in range(t, len(h), 2):
        v = reconstruct(own, 0, first, h[:k])
        if plan.move(v) != tuple(h[k][1:3]):
            raise ValueError("recorded path deviated from proof")


def compare(job):
    (g, i, _version, r), record = job
    if (record["group"], record["game"]) != (g, i):
        raise ValueError("missing or reordered evaluation")
    own = private_setup(r["board"], 0)
    h = r["events"]
    plans, checks = ev.screen(own, r["first"], h)
    change = terminal_finish.screen(own, r["first"], h)
    if change:
        checks["single"] = {"start": change[0], "at": change[0]}
    tests = record["tests"]
    if tests.keys() != checks.keys():
        raise ValueError("incorrect set of proofs")
    c = Counter()
    for mode, d in tests.items():
        expected = checks[mode]
        if {k: v for k, v in d.items() if k not in ("suffix", "seconds")} != {
            k: v for k, v in expected.items() if k != "seconds"
        } or ("suffix" in d) != ("at" in d):
            raise ValueError("changed decision or certificate")
        path = line(r, d)
        if arena.result(r["board"], r["first"], path) != 1:
            raise ValueError("claimed win not realized")
        if mode == "single":
            t, _, m, attack = change
            if (
                tuple(path[t][1:3]) != m
                or len(path) > t + 3
                or (len(path) == t + 3 and tuple(path[-1][1:3]) != attack)
            ):
                raise ValueError("wrong flag attack")
        else:
            verify_path(own, r["first"], path, plans[mode])
        c[mode] += 1
        c[f"{mode}_changed"] += "at" in d
    plan = plans.get("route")
    if plan:
        c[f"depth_{plan.depth}"] += 1
        c["dual"] += tests["route"]["dual"]
        c.update(tests["route"]["audit"])
        loose = tests.get("loose")
        t = tests["route"]["start"]
        if not loose or (t, plan.depth) < (loose["start"], loose["depth"]):
            c["earlier"] += 1
            # Check whether a larger allowance can remove the apparent advantage.
            usage = []
            v = plan.root
            other = route.search(
                v,
                tuple(h[t][1:3]),
                route.masks(v),
                precise=False,
                budgets=[(plan.depth, 100000)],
                usage=usage,
            )
            c[
                "retry_found"
                if other
                else ("retry_cutoff" if usage[-1][1] >= 100000 else "retry_failed")
            ] += 1
    before = return_audit.labels(own, r["first"], h)
    changed = line(r, tests.get("route", {}))
    after = return_audit.labels(own, r["first"], changed) if changed != h else before
    return c, before, after


def scores(pool, mode):
    values = []
    length = []
    for r, test in pool:
        h = line(r, test.get(mode, {}))
        values.append(1 if h != r["events"] else r["score"])
        length.append(len(h) - len(r["events"]))
    return {
        "wdl": [values.count(z) for z in (1, 0.5, 0)],
        "plies": sum(length),
        "faster": sum(x < 0 for x in length),
        "slower": sum(x > 0 for x in length),
        **arena.replan_eval.summary(values, [r["score"] for r, _ in pool], 4),
    }


def inputs(p):
    p.add_argument("results", type=Path)
    ev.inputs(p)


def paired(groups, path):
    with path.open() as f:
        return list(zip(ev.jobs(groups), map(json.loads, f), strict=True))


def run(results, output, runs, workers):
    arena.search.setup()
    work = paired(ev.datasets(runs), results)
    batches = {}
    with ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool:
        for n, (((g, i, version, r), record), counts) in enumerate(
            zip(work, pool.map(compare, work, chunksize=4), strict=True), 1
        ):
            tag = "new" if g == "131" else "old" + version
            data, stats = batches.setdefault(tag, ([], [Counter() for _ in range(3)]))
            data.append((r, record["tests"]))
            for s, x in zip(stats, counts, strict=True):
                s.update(x)
            if n % 128 == 0:
                print(n, flush=True)
    report = {}
    for tag, (data, (c, b, a)) in batches.items():
        report[tag] = {
            "games": len(data),
            "counts": c,
            "before": b,
            "after": a,
            "table": {m: scores(data, m) for m in ("base", *ev.MODES)},
        }
        print(tag, c, report[tag]["table"]["route"])
    with output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    inputs(p)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
