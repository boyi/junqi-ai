"""Evaluate pretraining, paired learning and fixed rules on identical forks."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.envs.game import private_setup
from junqi.search.sampling import match, opening
from junqi.search.tree import Evidence, Simulation
from scripts import value_sample as samples
from scripts import value_train as train

report = samples.report
data = samples.data
REPEAT = (4502137, 2048)
NETS = ("pre", "cold", "tuned")
MODES = ("base", "first", "both", "timing", "refit", *NETS, "veto")


def layouts():
    # Include the whole pretraining schedule, not just the paired prefix.
    groups = [
        {
            a
            for block in data.plain.gate_positions.pairs(seed, n)
            for b in block
            for a in report.layout(b)
        }
        for seed, n in (samples.PRETRAIN, *samples.BRANCH[1:], samples.TEST, REPEAT)
    ]
    strong = {
        a
        for _, _, b, _ in report.arena.ev.fresh.schedule(
            report.arena.ev.POOLS, *report.arena.SCHEDULE["137"]
        )
        for a in report.layout(b)
    }
    report.separate(*groups, strong)
    return {"fast": groups[-2], "repeat": groups[-1], "strong": strong}


def local(trees):
    training = []
    for path, (_, n) in zip(trees, samples.BRANCH, strict=True):
        rows = list(report.feed(path))
        if [r["game"] for r in rows] != list(range(2 * n)):
            raise ValueError("different training games")
        for r in rows:
            e = report.example(r, 2)
            training.append(report.rd.Example(len(training) // 2, e.nodes, e.scores))
    old = report.rd.learn(training[: 2 * samples.BRANCH[0][1]])
    return old, report.rd.learn(training)


def estimates(job, row, models):
    r = job[-1]
    own = private_setup(r["board"], 0)
    out = {}
    for k, node in row["nodes"].items():
        v = samples.before(own, r["first"], r["events"], row, k)
        out[k] = {
            name: net.values(v, tuple(node["old"]), tuple(node["move"]))
            for name, net in models.items()
        }
    return out


def check_worlds(v, old, move, policy, expected):
    """The referee replays two compatible assignments in opposite preference order."""
    ranks = Evidence(v.history).options
    armies = set()
    for desc in (False, True):
        prefs = {i: sorted(rs, reverse=desc) for i, rs in ranks.items()}
        assignment = match(prefs, sorted(ranks, key=lambda i: len(prefs[i])))
        army = opening(v)
        for i, r in assignment.items():
            army[i] = -r
        u = Simulation(army, v.history).decision()
        if u != v or policy.values(u, old, move) != expected:
            raise ValueError("changed prediction under hidden assignment")
        armies.add(tuple(army))
    return len(armies)


def audit_worlds(items, values, policy):
    counts = Counter()
    for ((_, _, _, r), row), estimates in zip(items, values, strict=True):
        own = private_setup(r["board"], 0)
        for k, node in row["nodes"].items():
            v = samples.before(own, r["first"], r["events"], row, k)
            count = check_worlds(
                v,
                tuple(node["old"]),
                tuple(node["move"]),
                policy,
                estimates[k]["tuned"],
            )
            counts[count] += 1
    return dict(counts)


def select(values, mode):
    """Follow only the child reached by the current policy."""
    key = ""
    for _ in range(2):
        if key not in values:
            break
        old, new = values[key]["tuned" if mode == "veto" else mode]
        take = new - old >= -0.1 if mode == "veto" else new > old
        key += str(int(take))
    return key.ljust(2, "0")


def diagnostic(rows, values, mode, second):
    q, y = [], []
    for row, pred in zip(rows, values, strict=True):
        for k, scores in pred.items():
            if bool(k) != second:
                continue
            q.append(scores[mode])
            y.append([data.outcome(row, (k + b).ljust(2, "0")) for b in "01"])
    if not q:
        return {"nodes": 0}
    q, y = np.array(q), np.array(y)
    pred, true = q[:, 1] - q[:, 0], y[:, 1] - y[:, 0]
    return {
        "nodes": len(q),
        "mse": float(np.mean((q - y) ** 2)),
        "delta_mse": float(np.mean((pred - true) ** 2)),
        "helpful": int(sum(true > 0)),
        "harmful": int(sum(true < 0)),
        "saved": int(sum((pred > 0) & (true > 0))),
        "avoided": int(sum((pred <= 0) & (true < 0))),
    }


def evaluate(items, audits, width, models, local_models):
    old, fit = local_models
    rows = [r for _, r in items]
    values = [estimates(j, r, models) for j, r in items]
    base = [r["base"] for r in rows]
    both = [data.outcome(r, "11") for r in rows]
    results = {}
    keys = {}
    for mode in MODES:
        if mode in NETS or mode == "veto":
            codes = [select(p, mode) for p in values]
        elif mode == "refit":
            codes = [fit.decide("timing", r["nodes"]) for r in rows]
        else:
            codes = [old.decide(mode, r["nodes"]) for r in rows]
        keys[mode] = codes
        scores = [data.outcome(r, k) for r, k in zip(rows, codes, strict=True)]
        results[mode] = {
            **report.arena.replan_eval.summary(scores, base, width),
            "wdl": [scores.count(x) for x in (1, 0.5, 0)],
            "rail": sum(a[k] for a, k in zip(audits, codes, strict=True)),
            "vs_both": report.arena.replan_eval.summary(scores, both, width),
            "choices": dict(Counter(codes)),
        }
    diag = {
        name: [diagnostic(rows, values, name, s) for s in (False, True)]
        for name in NETS
    }
    return {
        "games": len(items),
        "active": sum(bool(v) for v in values),
        "scores": results,
        "diagnostic": diag,
        "keys": keys,
        "predictions": values,
        "rail": audits,
    }


def run(output, fast, held, trees, weights, workers, repeat=None):
    report.arena.search.setup()
    groups = layouts()
    batch = "fast" if fast else ("repeat" if repeat else "strong")
    if fast or repeat:
        items = list(
            report.quick(*(fast or repeat), *(samples.TEST if fast else REPEAT))
        )
    else:
        items = list(report.strong([("137", held[0])], held[1]))
    _, audits, seen = report.checked(items, workers)
    if seen != groups[batch]:
        raise ValueError("wrong held-out layouts")
    models = {
        k: train.policy(p, k != "pre") for k, p in zip(NETS, weights, strict=True)
    }
    result = evaluate(items, audits, 4 if held else 2, models, local(trees))
    result["worlds"] = audit_worlds(items, result["predictions"], models["tuned"])
    print("hidden assignments per node", result["worlds"])
    with output.open("x") as f:
        json.dump(result, f)
    report.show(
        batch,
        {
            **result,
            "after_wait": sum("0" in q for q in result["predictions"]),
            "after_save": sum("1" in q for q in result["predictions"]),
        },
    )
    print(result["diagnostic"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fast", nargs=2, type=Path)
    g.add_argument("--repeat", nargs=2, type=Path)
    g.add_argument("--held", nargs=2, type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--trees", nargs=3, type=Path, required=True)
    p.add_argument("--weights", nargs=3, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
