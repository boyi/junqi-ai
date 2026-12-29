"""Fit the same risk estimator on first offers vs actual attacks, by board."""

import argparse
from pathlib import Path

import numpy as np

from junqi.models.mine_calibration import features, risk
from junqi.training.storage import records


def samples(path, category):
    for board, row in enumerate(records(path)):
        for game in row["pair"]:
            for x in game:
                if x[category] and (category == "first" or x["played"]):
                    yield board, x


def matrix(path, category):
    ids, rows = zip(*samples(path, category), strict=True)
    design = [features(x["prob"], x["j"], x["t"]) for x in rows]
    return np.asarray(ids), np.array(design), np.array([float(x["mine"]) for x in rows])


def solve(x, y, ridge):
    # Newton updates with backtracking. Intercept is unpenalized.
    beta = np.zeros(x.shape[1])
    penalty = ridge * np.eye(len(beta))
    penalty[0, 0] = 0.0

    def objective(w):
        z = x @ w
        return (np.logaddexp(0, z) - y * z).mean() + 0.5 * w @ penalty @ w

    for _ in range(60):
        p = 1 / (1 + np.exp(np.clip(-x @ beta, -60, 60)))
        gradient = x.T @ (p - y) / len(y) + penalty @ beta
        if np.max(abs(gradient)) < 1e-8:
            return beta
        curvature = x.T @ ((p * (1 - p))[:, None] * x) / len(y) + penalty
        d = np.linalg.solve(curvature, gradient)
        step = 1.0
        while step > 1e-8 and objective(beta - step * d) > objective(beta):
            step *= 0.5
        beta -= step * d
    raise RuntimeError("calibration did not converge")


def train(path, category):
    ids, x, y = matrix(path, category)
    results = {}
    for reg in (0.0001, 0.001, 0.01, 0.1):
        z = np.empty(len(y))
        for f in range(5):
            test = ids % 5 == f
            z[test] = x[test] @ solve(x[~test], y[~test], reg)
        results[reg] = float((np.logaddexp(0, z) - y * z).mean())
    best = min(results, key=results.get)
    return solve(x, y, best).tolist(), results


def compare(weights, path, category):
    _ids, rows = zip(*samples(path, category), strict=True)
    y = np.array([float(x["mine"]) for x in rows])
    print(path.stem, category, len(y), int(y.sum()))
    probs = dict(
        zip(("single", "joint"), np.array([x["prob"] for x in rows]).T, strict=True)
    )
    for k, w in weights.items():
        probs[k] = np.array([risk(w, x["prob"], x["j"], x["t"]) for x in rows])
    for k, p in probs.items():
        q = np.clip(p, 1e-9, 1 - 1e-9)
        print(
            k,
            round(p.sum().item(), 3),
            round(((p - y) ** 2).mean().item(), 6),
            round(-(y * np.log(q) + (1 - y) * np.log1p(-q)).mean().item(), 6),
        )


def fit(dev):
    weights = {}
    for name in ("first", "played"):
        weights[name], loss = train(dev, name)
        print(name, loss, weights[name])
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dev", type=Path)
    parser.add_argument("validation", type=Path, nargs="*")
    args = parser.parse_args()
    weights = fit(args.dev)
    for path in args.validation:
        for k in ("first", "played", "available", "alt"):
            compare(weights, path, k)
