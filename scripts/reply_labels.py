"""Evaluate two continuation teachers against the same search-to-terminal prefix."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.search.probe import MARGIN, value, weights
from junqi.training.storage import records


def traces(rows):
    counts = Counter()
    for row in rows:
        route = row["alt"][1] != row["move"][1]
        for branch, trace in enumerate(row["trace"]):
            for turn, step in enumerate(trace):
                key = ("response", "follow")[turn]
                counts[key] += 1
                counts[f"{key}_changed"] += int(step["fast"] != step["search"])
                if route and branch % 2 and turn:
                    counts["routes"] += 1
                    # The opponent moves in the opposite orientation. Reaching an
                    # empty square after the target left is not an attack on it.
                    left = trace[0]["search"][0] == 59 - row["move"][1]
                    counts["left"] += int(left)
                    for field in ("available", "fast_clear", "search_clear"):
                        counts[field] += int(step[field])
                        counts[f"still_{field}"] += int(not left and step[field])
    return counts


def gain(scores):
    a = np.asarray(scores, float)
    if a.ndim != 2 or a.shape[1] != 4 or not np.isin(a, [0, 0.5, 1]).all():
        raise ValueError("expected two pairs of terminal scores")
    return a[:, 1::2] - a[:, ::2]


def evaluate(check, full, models):
    if not full or len(full) > len(check):
        raise ValueError("expected a nonempty validation prefix")
    for r, v in zip(full, check[: len(full)], strict=True):
        if any(
            r[k] != v[k] for k in ("game", "ply", "move", "alt", "boards", "x", "trace")
        ):
            raise ValueError("different positions or guided moves")
    target = np.array([r["score"] for r in full])
    y = gain(target)
    result = {"validation": len(check), "full": len(full), "decisions": traces(check)}
    errors = {}
    for name, key in (("reply", "score"), ("quick", "quick")):
        pred = np.array([v[key] for v in check[: len(full)]])
        errors[name] = ((gain(pred) - y) ** 2).mean(axis=1)
        result[name] = {"same": int((target == pred).sum()), "mse": errors[name].mean()}
    # Resample whole positions, keeping both worlds and both moves together.
    diff = errors["reply"] - errors["quick"]
    samples = np.random.default_rng(492).choice(diff, (5000, len(diff))).mean(axis=1)
    result["mse_diff"] = [diff.mean(), *np.quantile(samples, [0.025, 0.975])]
    result["choices"] = {}
    for name, model in models.items():
        take = [value(model, r["x"]) > MARGIN for r in full]
        result["choices"][name] = {
            "count": sum(take),
            "gain": y[take].sum(axis=0).tolist(),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("check", type=Path)
    p.add_argument("full", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    a = p.parse_args()
    models = {f.stem: weights(json.loads(f.read_text())["weights"]) for f in a.models}
    print(
        json.dumps(
            evaluate(list(records(a.check)), list(records(a.full)), models), indent=2
        )
    )
