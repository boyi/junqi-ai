"""Separate the quality of the played paths from the paired predictions made at the fork."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, median

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models.early_value import predict
from junqi.search import opening_vote as vote
from scripts import early_fit as fit
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import reflection_report as original
from scripts.replan_eval import summary

METHODS = ("paired", "value", "bank", "both")
MOVES = ("leader", "revision")


def played(models, own, f, h, y):
    """Post-game diagnostic. Never called from a decision."""
    result = []
    for depth in models[0].steps:
        stop = f + depth
        if len(h) <= stop:
            # Terminal score is already public at this horizon.
            result.append(y)
        else:
            v = reconstruct(own, 0, f, h[:stop])
            result.append(predict(models, [v])[0])
    return result


def response(lines, events, move):
    """Predict the public result, then a response conditional on that public event."""
    if (
        len(lines) != 4 * vote.COUNT
        or not events
        or events[0][1:3] != list(move)
        or any(len(p) not in (1, 2) or p[0][:3] != [0, *move] for p in lines)
    ):
        raise ValueError("unmatched response predictions")
    compatible = [p for p in lines if p[0] == events[0]]
    out = {
        "matched": len(compatible) / len(lines),
        "joint": sum(p == events[:2] for p in lines) / len(lines),
    }
    if len(events) > 1:
        actual = tuple(events[1][1:3])
        counts = Counter(tuple(p[1][1:3]) for p in compatible if len(p) == 2)
        if counts:
            top = min(counts, key=lambda m: (-counts[m], m))
            out.update(hit=top == actual, mass=counts[actual] / len(compatible))
    return out


def unpack(p):
    a, b = p["legacy"], p["empirical"]
    out = {
        "paired": a["old"],
        "value": a["public"],
        "bank": b["old"],
        "both": b["public"],
    }
    for gains in out.values():
        if len(gains) != 2 or any(
            len(z) != 2 or any(not isfinite(x) or abs(x) > 1 for x in z) for z in gains
        ):
            raise ValueError("invalid margins")
    if a["archived"] != 0 or not 0 <= b["archived"] <= 2 * vote.COUNT:
        raise ValueError("invalid archive count")
    return out


@torch.no_grad()
def audit(models, g, r, p, history):
    if tuple(p.get("steps", fit.STEPS)) != models[0].steps:
        raise ValueError("different prediction horizons")
    row = original.audit(g, r, history)
    row["steps"] = models[0].steps
    if any(p.get(k) != r.get(k) for k in ("key", "old", "prefix", "reason", "offer")):
        raise ValueError("different opening at prediction")
    s = row["scores"]
    if "moves" not in row:
        if any(k in p for k in ("legacy", "empirical", "move")):
            raise ValueError("unexplained offer")
        for m in METHODS:
            s[m] = s["base"]
        return row
    moves = row["moves"]
    values = unpack(p)
    if values["paired"] != r["gains"]:
        raise ValueError("failed to reproduce 172 estimator")
    predictions = {}
    for k, x in values.items():
        side = MOVES[int(vote.prefer(x))]
        if k == "paired" and moves[k] != moves[side]:
            raise ValueError("baseline comparison changed")
        moves[k], s[k] = moves[side], s[side]
        row["metrics"][k] = row["metrics"][side]
        predictions[k] = [mean(z) for z in zip(*x, strict=True)]
    if list(moves["both"]) != p["move"]:
        raise ValueError("different live decision")
    # Realized prefixes enter the analysis only after all four choices are final.
    f = g["first"]
    own = private_setup(g["board"], 0)
    ys = []
    remaining = []
    responses = {}
    for index, name in enumerate(MOVES):
        h = g["events"] if moves[name] == moves["base"] else r["line"]
        remaining.append(len(h) - f)
        ys.append(played(models, own, f, h, s[name]))
        for src in ("legacy", "empirical"):
            lines = p[src]["replies"]
            if len(lines) != 2:
                raise ValueError("need a reply sample for each move")
            responses.setdefault(src, []).append(
                response(lines[index], h[f : f + 2], moves[name])
            )
    predictions["played"] = [b - a for a, b in zip(*ys, strict=True)]
    row.update(
        predictions=predictions,
        responses=responses,
        archived=p["empirical"]["archived"],
        estimate_seconds=p["seconds"],
        realized=ys,
        remaining=remaining,
        terminal=[s[k] for k in MOVES],
    )
    return row


def roles(control):
    for g in games.stream(control):
        if g["group"] not in ("172", "173"):
            raise ValueError("a held-out schedule is required")
        for s in (0, 1):
            yield match.role(g, s)


def history():
    return {
        original.front(a[30:])
        for _, _, b, _ in games.schedule(fit.COHORTS)
        for a in (b, games.flip(b))
    }


def dataset(model, control, trial, predictions):
    models, _ = fit.load(model)
    seen = history()
    with trial.open() as t, predictions.open() as p:
        for g, r, b in zip(
            roles(control), map(json.loads, t), map(json.loads, p), strict=True
        ):
            yield audit(models, g, r, b, seen)


def diagnostics(rows):
    truth = [r["terminal"][1] - r["terminal"][0] for r in rows]
    print(
        "different", sum(bool(d) for d in truth), "zero MSE", mean(d * d for d in truth)
    )
    for name in (*METHODS, "played"):
        estimates = [r["predictions"][name] for r in rows]
        results = []
        for xs in (
            [x for x, y in estimates],
            [y for x, y in estimates],
            list(map(mean, estimates)),
        ):
            pairs = list(zip(xs, truth, strict=True))
            results.append(
                (
                    sum((x > 0) == (d > 0) for x, d in pairs if d),
                    round(mean((x - d) ** 2 for x, d in pairs), 6),
                )
            )
        print(name, "correct vs MSE", results)
    for name in ("legacy", "empirical"):
        values = [x for r in rows for x in r["responses"][name]]
        covered = [v for v in values if "hit" in v]
        print(
            name,
            len(values),
            mean(v["matched"] for v in values),
            mean(v["joint"] for v in values),
            len(covered),
            sum(v["hit"] for v in covered),
            mean(v["mass"] for v in covered) if covered else None,
        )
    print(
        "archive",
        Counter(r["archived"] for r in rows),
        "median CPU",
        median(r["estimate_seconds"] for r in rows),
    )


def report(rows):
    active = [r for r in rows if "moves" in r]
    print(len(rows), "offers", len(active))
    for m in ("base", *MOVES, *METHODS):
        metrics = Counter()
        for r in active:
            metrics.update(r["metrics"][m])
        scores = original.scores(rows, m)
        print(
            m,
            Counter(scores),
            sum(r["moves"][m] != r["moves"]["base"] for r in active),
            summary(scores, original.scores(rows, "base"), 8),
            dict(metrics),
        )
    print(
        "both vs paired",
        summary(original.scores(rows, "both"), original.scores(rows, "paired"), 8),
    )
    if active:
        diagnostics(active)
    for k in (True, False):
        part = [r for r in rows if r["seen"] == k]
        print(
            "seen",
            k,
            len(part),
            sum("moves" in r for r in part),
            {m: original.difference(part, m, "base") for m in METHODS},
        )
    for r in active:
        print(json.dumps(r, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("model", "control", "trial", "predictions"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    report(list(dataset(a.model, a.control, a.trial, a.predictions)))
