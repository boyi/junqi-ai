"""Learn conditional one-step probe advantages from matched terminal returns."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.search.probe import MARGIN, WIDTH, value, weights
from junqi.training.storage import records


def arrays(files, label="score"):
    samples = [r for f in files for r in records(f)]
    boards = {b for r in samples for b in r["boards"]}
    if len(boards) != 2 * len(samples) or any(len(r["boards"]) != 2 for r in samples):
        raise ValueError("expected two distinct boards per pair")
    x = np.asarray([s["x"] for s in samples], float)
    if x.shape != (len(samples), WIDTH) or not np.isfinite(x).all():
        raise ValueError("invalid probe features")
    y = np.asarray([s[label] for s in samples], float)
    if y.shape != (len(samples), 4) or not np.isin(y, [0, 0.5, 1]).all():
        raise ValueError("expected two pairs of terminal scores")
    return x, y[:, 1::2] - y[:, ::2], boards


def fit(files, check, *, quick=False):
    label = "quick" if quick else "score"
    x, y, train = arrays(files, label)
    a, b, test = arrays([check], label)
    if train & test:
        raise ValueError("overlapping training and validation boards")
    penalty = np.eye(x.shape[1]) * 24
    penalty[0, 0] = 0
    coef = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    model = weights(coef.T.tolist())
    take = np.array([value(model, row) > MARGIN for row in a])
    return {
        "weights": model,
        "positions": len(x),
        "validation": len(a),
        "delta": y.mean(axis=0).tolist(),
        "validation_delta": b.mean(axis=0).tolist(),
        "mse": ((a @ coef - b) ** 2).mean(axis=0).tolist(),
        "constant_mse": ((y.mean(axis=0) - b) ** 2).mean(axis=0).tolist(),
        "selected": int(take.sum()),
        "selected_total": b[take].sum(axis=0).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--check", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--quick", action="store_true", help="use the paired neural-only control")
    a = p.parse_args()
    a.output.write_text(
        json.dumps(fit(a.files, a.check, quick=a.quick), indent=2, allow_nan=False) + "\n"
    )
