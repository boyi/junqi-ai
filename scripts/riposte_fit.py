"""Fit only on batches 163-166. The two 167 batches test reply prediction."""

import argparse
import json
from pathlib import Path

from junqi.models import riposte as model
from scripts.return_eval import SCHEDULE


def read(path, tags):
    keys = (
        (tag, k, s)
        for tag in tags
        for k in range(1, SCHEDULE[tag][1] * 4 + 1)
        for s in (0, 1)
    )
    with path.open() as f:
        for key, g in zip(keys, map(json.loads, f), strict=True):
            if tuple(g["key"]) != key:
                raise ValueError("wrong order or repeated role")
            steps = [r["t"] for r in g["rows"]]
            if steps != sorted(set(steps)):
                raise ValueError("duplicate or disordered decision")
            yield g


def flatten(games, tags):
    return [
        (g["key"][0], r["x"], r["y"])
        for g in games
        if g["key"][0] in tags
        for r in g["rows"]
    ]


def report(models, rows):
    print("decisions", len(rows))
    for label in model.HEADS:
        truth = [int(y[label]) for _, _, y in rows]
        print(label, "actual", sum(truth))
        estimates = {
            name: [model.predict(head, x, label) for _, x, _ in rows]
            for name, head in models.items()
        }
        estimates["marginals"] = [
            x["naive"]
            if label == "bad"
            else x["win"] * x["away_any" if label == "other" else "same_any"]
            for _, x, _ in rows
        ]
        for name, p in estimates.items():
            brier = sum((a - b) ** 2 for a, b in zip(p, truth, strict=True)) / len(rows)
            print(name, round(sum(p), 2), round(brier, 6))
            if label == "bad":
                for threshold in (0.30, 0.45, 0.60):
                    subset = [
                        (a, b) for a, b in zip(p, truth, strict=True) if a >= threshold
                    ]
                    print(
                        threshold,
                        len(subset),
                        round(sum(a for a, b in subset), 1),
                        sum(b for a, b in subset),
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--fit", type=Path)
    task.add_argument("--test", type=Path)
    a = p.parse_args()
    if a.fit:
        data = list(read(a.input, model.TRAIN + model.CHECK))
        fit = flatten(data, model.TRAIN)
        print("training", len(fit))
        models = {
            key: model.fit(fit, recent=key == "full") for key in ("full", "reduced")
        }
        with a.fit.open("x") as f:
            json.dump(models, f, allow_nan=False)
        report(models, flatten(data, model.CHECK))
    else:
        models = json.loads(a.test.read_text())
        report(models, flatten(read(a.input, ("168",)), ("168",)))
