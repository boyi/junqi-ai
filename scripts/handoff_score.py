"""Fit on full-score differences. Keep both roles of each opening in one fold."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.models import handoff as model
from junqi.search import handoff_forecast as sim
from scripts import handoff_data
from scripts.replan_eval import summary


def train(rows, skip=None):
    if any(r.key[0] not in handoff_data.trial.OLD for r in rows):
        raise ValueError("test cohort in training")
    return model.fit(
        [
            (r.features, r.alternative - r.base)
            for r in rows
            if r.features and r.key[0] != skip
        ]
    )


def calibration(rows):
    result = {}
    for mode in sim.NAMES:
        scores = {}
        for key in (
            "stay",
            "follow",
            "win",
            "hold",
            "counter",
            "race",
            "value4",
            "value12",
        ):
            est = [r.features[mode][key] for r in rows]
            actual = [
                r.labels[key] if key in r.labels else r.alternative - r.base
                for r in rows
            ]
            scores[key] = {
                "observed": sum(actual),
                "estimate": sum(est),
                "mse": sum((x - y) ** 2 for x, y in zip(est, actual, strict=True))
                / len(rows),
            }
        result[mode] = scores
    return result


def report(rows, fitted=None):
    forks = [r for r in rows if r.features]
    if not forks:
        raise ValueError("no scored opportunities")
    folds = {r.key[0] for r in rows}
    heads = {
        tag: fitted if fitted is not None else train(rows, skip=tag) for tag in folds
    }
    picks = {r.key: model.decisions(heads[r.key[0]], r.features) for r in forks}
    points = [r.base for r in rows]
    result = {
        "roles": len(rows),
        "baseline": Counter(points),
        "blocked": sum(r.blocked for r in rows),
        "calibration": calibration(forks),
        "policies": {},
    }
    for name in model.POLICIES:
        chosen = [r for r in forks if picks[r.key][name]]
        sc = [
            r.alternative if r.features and picks[r.key][name] else r.base for r in rows
        ]
        counts = Counter()
        for r in chosen:
            counts.update(r.labels)
        result["policies"][name] = {
            "changes": len(chosen),
            "scores": Counter(sc),
            "total": sum(sc),
            "effect": summary(sc, points, 8),
            "events": counts,
        }
    details = []
    for r in forks:
        pred = {
            name: model.predict(heads[r.key[0]], r.features, name)
            for name in model.MODELS
        }
        details.append(
            {
                "key": r.key,
                "base": r.base,
                "alternative": r.alternative,
                "labels": r.labels,
                "predicted": pred,
                "selected": picks[r.key],
            }
        )
    result["forks"] = details
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trials", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--fit", type=Path)
    task.add_argument("--test", type=Path)
    a = p.parse_args()
    rows = [
        r
        for r, _ in handoff_data.read(a.paths, a.trials, a.features, test=bool(a.test))
    ]
    result = report(rows, json.loads(a.test.read_text()) if a.test else None)
    if a.fit:
        with a.fit.open("x") as f:
            json.dump(train(rows), f, allow_nan=False)
    print(json.dumps(result, allow_nan=False))
