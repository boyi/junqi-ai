"""Join frozen decisions to the two audited paths. Each role contributes one result."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median

from junqi.search import opening_vote as vote
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import reflection_report as original
from scripts.replan_eval import summary

METHODS = ("long", "always", "distill", "sampled")


def decision(moves, p):
    gains = p["gains"]
    if len(gains) != 2 or any(
        len(z) != 2 or any(not isfinite(x) or abs(x) > 1 for x in z) for z in gains
    ):
        raise ValueError("wrong forecast")
    for k in ("seconds", "archived"):
        if not isfinite(p[k]) or p[k] < 0:
            raise ValueError("invalid forecast metadata")
    if p["archived"] > 2 * vote.COUNT:
        raise ValueError("invalid draw count")
    label = "revision" if vote.prefer(gains) else "leader"
    if tuple(p["move"]) != moves[label]:
        raise ValueError("different choice")
    return label


def audit(g, r, p):
    if any(r.get(k) != p.get(k) for k in ("key", "prefix", "old", "reason", "offer")):
        raise ValueError("prediction and replay differ")
    row = original.audit(g, r, set())
    if "moves" not in row:
        if any(k in p for k in METHODS):
            raise ValueError("unexpected prediction")
        for k in METHODS:
            row["scores"][k] = row["scores"]["base"]
        return row
    if len({p[k]["archived"] for k in METHODS}) != 1:
        raise ValueError("draw count changed")
    row["timing"] = {}
    for k in METHODS:
        chosen = decision(row["moves"], p[k])
        row["timing"][k] = p[k]["seconds"]
        for field in ("moves", "metrics", "scores"):
            row[field][k] = row[field][chosen]
    return row


def source(path):
    for g in games.stream(path):
        if g["group"] not in ("172", "173", "175"):
            raise ValueError("wrong cohort")
        for side in (0, 1):
            yield match.role(g, side)


def combine(a, b):
    if any(a.get(k) != b.get(k) for k in ("key", "prefix", "old", "reason", "offer")):
        raise ValueError("different sampling start")
    if "sampled" in a or any(k in b for k in METHODS[:-1]):
        raise ValueError("different forecast type")
    if b.get("reason") == "offer" and "sampled" not in b:
        raise ValueError("missing sampled forecast")
    return dict(a, sampled=b["sampled"]) if "sampled" in b else a


def dataset(control, trial, predictions, draws):
    with trial.open() as t, predictions.open() as p, draws.open() as d:
        for g, r, a, b in zip(
            source(control),
            map(json.loads, t),
            map(json.loads, p),
            map(json.loads, d),
            strict=True,
        ):
            yield audit(g, r, combine(a, b))


def report(rows):
    active = [r for r in rows if "moves" in r]
    print("roles", len(rows), "offers", len(active))
    for k in ("base", *METHODS):
        scores = original.scores(rows, k)
        totals = Counter()
        for r in active:
            totals.update(r["metrics"][k])
        print(
            k,
            Counter(scores),
            totals,
            median([r["timing"][k] for r in active])
            if k != "base" and active
            else None,
        )
    for k, ref in (
        ("long", "base"),
        ("always", "base"),
        ("distill", "base"),
        ("distill", "long"),
        ("distill", "always"),
        ("sampled", "base"),
        ("sampled", "distill"),
    ):
        changes = sum(r["moves"][k] != r["moves"][ref] for r in active)
        print(
            k,
            ref,
            changes,
            summary(original.scores(rows, k), original.scores(rows, ref), 8),
        )
    for r in active:
        if len({r["moves"][k] for k in METHODS}) > 1:
            print(json.dumps(r, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("draws", type=Path)
    a = p.parse_args()
    report(list(dataset(a.control, a.trial, a.predictions, a.draws)))
