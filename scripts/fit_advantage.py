"""Regress alternate minus incumbent return and tune a switch margin on held-out games."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.search.advantage import RAID, WIDTH, model
from junqi.training.storage import records

MARGINS = (0.0, 0.01, 0.025, 0.05, 0.075)


def arrays(files, check=False):
    rows = [r for path in files for r in records(path)]
    boards = {r["board"] for r in rows}
    if not rows or len(boards) != len(rows):
        raise ValueError("expected one decision per distinct board")

    def matrix(field, width):
        x = np.asarray([r[field] for r in rows], float)
        if x.shape != (len(rows), width) or not np.isfinite(x).all():
            raise ValueError("invalid training matrix")
        return x

    scores = matrix("scores", 2)
    if not np.isin(scores, [0, 0.5, 1]).all():
        raise ValueError("expected terminal scores")
    return (
        matrix("x", WIDTH),
        scores[:, 1] - scores[:, 0],
        boards,
        matrix("check", WIDTH) if check else None,
    )


def report(x, y, second, w, margin):
    first = ((x @ w) > margin) & (x[:, RAID] <= 0)
    take = first & ((second @ w) > margin) & (second[:, RAID] <= 0)
    outcomes = np.where(take, y, 0.0)
    return {
        "pairs": len(y),
        "margin": margin,
        "proposals": int(first.sum()),
        "proposed_total": float(y[first].sum()),
        "accepted": int(take.sum()),
        "improved": int((outcomes > 0).sum()),
        "worsened": int((outcomes < 0).sum()),
        "total": float(outcomes.sum()),
        "per_decision": float(outcomes.mean()),
        "se": float(outcomes.std() / np.sqrt(len(y))),
    }


def fit(files, check):
    x, y, train, _ = arrays(files)
    a, b, valid, second = arrays([check], True)
    if train & valid:
        raise ValueError("overlapping training and validation boards")
    mid = len(b) // 2
    if not mid:
        raise ValueError("need distinct tuning and diagnostic games")
    # Swapping the two actions negates the feature vector and terminal gain.
    # No intercept, the prediction must change sign as well.
    coef = np.linalg.solve(x.T @ x + 16 * np.eye(WIDTH), x.T @ y)
    grid = [report(a[:mid], b[:mid], second[:mid], coef, m) for m in MARGINS]
    # Prefer the larger margin on a tie. The second half is read only for reporting.
    chosen = max(grid, key=lambda r: (r["per_decision"] - r["se"], r["margin"]))
    weights, margin = model(coef.tolist(), chosen["margin"])
    test = report(a[mid:], b[mid:], second[mid:], coef, margin)
    return {
        "weights": weights,
        "margin": margin,
        "train": len(y),
        "train_mean": float(y.mean()),
        "tuning": grid,
        "test": test,
        "test_mse": float(np.mean((a[mid:] @ coef - b[mid:]) ** 2)),
        "zero_mse": float(np.mean(b[mid:] ** 2)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--check", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(fit(a.files, a.check), indent=2, allow_nan=False) + "\n"
    )
