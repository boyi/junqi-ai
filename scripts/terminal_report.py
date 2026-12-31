"""Blind decisions first. Only then compare with paired tournament outcomes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts import terminal_eval as ev
from scripts.terminal_probe import restore

MODES = ("base", "early", "forecast", "intent", *ev.policy.MODES)


def switch(branches, ballot, mode):
    if mode == "base" or "early" not in branches:
        return False
    if mode in ev.policy.MODES:
        return ballot.accept(mode)
    return ev.arena.select(branches, mode) == "early"


def population(group, version):
    return "new" if group == "130" else "old" + version


def flips(ballot):
    """Omit one paired army at a time, keeping all four margins as strict sums."""
    a, b, c, d = ballot.margins()
    changed = 0
    for i, (u, v) in enumerate(ballot.gains()):
        first, second = (u + v, 0) if i < ev.arena.plan.DRAWS else (0, u + v)
        pick = min(a - u, b - v, c - first, d - second) > 0
        changed += pick != ballot.accept()
    return changed


def coverage(counts, info, old, new):
    """Separate matching a move from matching its publicly observed outcome."""
    for arm, game in enumerate((old, new)):
        actual = game["events"][info["ply"] - 1 :]
        for depth in (2, 3, 4):
            if len(actual) < depth:
                continue
            counts[f"arms_{depth}"] += 1
            for name, k in (("fast", arm), ("reply", arm + 2)):
                label = f"{name}_{depth}"
                t = depth - 1
                hit = False
                for quartet in info["paths"]:
                    line = quartet[k]
                    if len(line) < depth or line[:t] != actual[:t]:
                        continue
                    counts[label + "_prefixes"] += 1
                    if line[t][:3] != actual[t][:3]:
                        continue
                    counts[label + "_moves"] += 1
                    hit |= line[t] == actual[t]
                    if actual[t][3]:
                        counts[label + "_combats"] += 1
                        counts[label + "_results"] += line[t][3] == actual[t][3]
                counts[label] += hit


def summarize(groups, rows, *, audit=False):
    results = {}
    diagnostics = {}
    for g, (version, data, branches) in groups.items():
        tag = population(g, version)
        pool = results.setdefault(tag, [])
        stats = diagnostics.setdefault(tag, Counter())
        for i, r in enumerate(data, 1):
            d = branches.get(i, {})
            ballot, info = rows.get((g, i), (None, None))
            if ("early" in d) != (ballot is not None):
                raise ValueError("missing or extra terminal decision")
            picks = {m: switch(d, ballot, m) for m in MODES}
            before = r["score"]
            after = d.get("early", r)["score"]
            pool.append((picks, before, after, ballot, info))
            if ballot and ballot.rows:
                n = flips(ballot)
                stats["sensitive"] += n > 0
                stats["sensitive_accepted"] += n > 0 and picks["agree"]
                coverage(stats, info, r, d["early"])
            if ballot and (before != after or picks["agree"]):
                print(
                    "decision",
                    g,
                    i,
                    info["ply"],
                    ballot.margins(),
                    before,
                    after,
                    [m for m in MODES if picks[m]],
                    "flips",
                    flips(ballot),
                )
    report = {}
    for tag, pool in results.items():
        base = [before for _, before, _, _, _ in pool]
        actual, times, margins = [], [], []
        for _, before, after, ballot, info in pool:
            if ballot is not None:
                times.extend(info["seconds"])
            if ballot and ballot.rows:
                actual.append(after - before)
                margins.append(ballot.margins())
        predictions = {}
        if actual:
            a, b, c, d = np.asarray(margins).T / (
                len(ev.policy.SEEDS) * ev.arena.plan.DRAWS
            )
            delta = np.asarray(actual)
            for k, p in (
                ("fast", a),
                ("reply", b),
                ("mean", (a + b) / 2),
                ("zero", np.zeros_like(a)),
            ):
                predictions[k] = {
                    "same_direction": int((p * delta > 0).sum()),
                    "wrong_direction": int((p * delta < 0).sum()),
                    "squared_error": float(np.mean((p - delta) ** 2)),
                }
            predictions["opposite_methods"] = int((a * b < 0).sum())
            predictions["opposite_batches"] = int((c * d < 0).sum())
            predictions["changed_score"] = int((delta != 0).sum())
        table = {}
        for m in MODES:
            scores = [after if p[m] else before for p, before, after, _, _ in pool]
            table[m] = {
                "changes": sum(int(p[m]) for p, *_ in pool),
                "wdl": [scores.count(x) for x in (1, 0.5, 0)],
                "score": sum(scores),
                **ev.arena.replan_eval.summary(scores, base, 4),
            }
        report[tag] = {
            "games": len(base),
            "eligible": len(times) // 2,
            "estimated": len(actual),
            "seconds": np.quantile(times, [0.5, 0.95, 1]).tolist() if times else [],
            "forecasts": predictions,
            "diagnostics": diagnostics[tag],
            "table": table,
        }
    if audit:
        for tag, counts in safety(groups, rows).items():
            report[tag]["tactics"] = counts
    return report


def safety(groups, rows):
    totals = {}
    for g, (version, data, branches) in groups.items():
        tag = population(g, version)
        c = totals.setdefault(tag, {k: Counter() for k in ("base", "agree")})
        for i, r in enumerate(data, 1):
            d = branches.get(i, {})
            own = ev.private_setup(r["board"], 0)
            old = ev.audit.labels(own, r["first"], r["events"])
            c["base"].update(old)
            if switch(d, rows.get((g, i), (None, None))[0], "agree"):
                old = ev.audit.labels(own, r["first"], d["early"]["events"])
            c["agree"].update(old)
    return totals


def verify(groups, rows, g, i):
    version, data, branches = groups[g]
    if not 1 <= i <= len(data):
        raise ValueError("unknown game")
    r = data[i - 1]
    d = branches.get(i, {})
    expected = rows.get((g, i), (None, None))[0]
    target = d["early"] if switch(d, expected, "agree") else r
    for side in (0, 1):
        trial = ev.policy.Trial(*ev.arena.controller(version))
        actual = ev.arena.play(trial, r["board"], r["first"], side)
        if trial.ballot != expected or actual != (target["events"], target["score"]):
            raise ValueError("direct play differs from the matched result")
    print("direct both seats", g, i, target["score"], flush=True)


def repeat(case, expected, original, count):
    """Vary only the draws. No score from the tournament enters this diagnostic."""
    if count < 1:
        raise ValueError("need a positive number of seed pairs")
    rule, post = restore(case, expected, 0)
    own, first, h = case.own, case.first, case.history
    records = []
    for j in range(count):
        seeds = tuple(s + 2 * j for s in ev.policy.SEEDS)
        b = ev.policy.evaluate(rule, own, 0, first, h, post, seeds=seeds)
        if j == 0 and b != original:
            raise ValueError("first draw changed")
        records.append(
            {
                "seeds": seeds,
                "size": len(b.rows),
                "margins": b.margins(),
                "pick": b.accept(),
            }
        )
    return records


@torch.no_grad()
def run(samples, output, runs, audit, verify_all, checks, repeats):
    ev.arena.search.setup()
    groups = ev.datasets(runs)
    rows = ev.load(groups, samples)
    stats = summarize(groups, rows, audit=audit)
    selected = {(g, int(i)) for g, i in checks}
    if verify_all:
        selected.update(key for key, (b, _) in rows.items() if b.accept())
    for g, i in sorted(selected):
        verify(groups, rows, g, i)
    work = {case.key: (case, o) for case, o in ev.cases(groups)}
    for g, game, count in repeats:
        key = g, int(game)
        case, offer = work[key]
        r = repeat(case, offer, rows[key][0], int(count))
        stats[population(g, case.version)].setdefault("draws", {})[f"{g}/{game}"] = r
        print("seed pairs", g, game, sum(x["pick"] for x in r), len(r), flush=True)
    with output.open("x") as f:
        json.dump(stats, f, indent=2)
    for name, m in stats.items():
        print(name, m["games"], m["eligible"], m["forecasts"])
        for k, v in m["table"].items():
            print(k, v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("samples", type=Path)
    p.add_argument("output", type=Path)
    ev.inputs(p)
    p.add_argument("--audit", action="store_true")
    p.add_argument(
        "--repeat",
        dest="repeats",
        action="append",
        nargs=3,
        metavar=("GROUP", "GAME", "COUNT"),
        default=[],
        help="test additional seed pairs, counting the original as the first pair",
    )
    p.add_argument(
        "--verify-all",
        action="store_true",
        help="rerun each accepted decision from the opening",
    )
    p.add_argument(
        "--verify",
        dest="checks",
        nargs=2,
        metavar=("GROUP", "GAME"),
        action="append",
        default=[],
    )
    run(**vars(p.parse_args()))
