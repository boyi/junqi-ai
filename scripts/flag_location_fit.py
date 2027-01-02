"""Fit on entire old opening batches. Print test metrics only after freezing."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.models import headquarters as hq
from scripts import flag_location_rows as data

RIDGE = (0.25, 1, 4, 16, 64)


def fit(rows, penalty, *, gate=False):
    x = np.array([r["z" if gate else "x"] for r in rows])
    y = np.array([r["ring"] if gate else r["flag"] == 1 for r in rows], dtype=float)
    w = np.zeros(x.shape[1])
    for _ in range(24):
        p = 1 / (1 + np.exp(-(x @ w).clip(-40, 40)))
        grad = x.T @ (p - y) + penalty * w
        h = (x.T * (p * (1 - p))) @ x + penalty * np.eye(len(w))
        w -= np.linalg.solve(h, grad)
    return hq.Model(tuple(np.rint(w * hq.SCALE).astype(int).tolist()))


def brier(model, rows):
    return sum((model.left(r["x"]) - (r["flag"] == 1)) ** 2 for r in rows) / len(rows)


def train(rows):
    if {r["key"][0] for r in rows} != set(data.TRAIN):
        raise ValueError("use only the training cohorts")
    a = [r for r in rows if r["key"][0] in data.TRAIN[:-2]]
    b = [r for r in rows if r["key"][0] in data.TRAIN[-2:]]
    valid = {k: brier(fit(a, k), b) for k in RIDGE}
    chosen = min(valid, key=valid.get)
    print("validate", len(b), valid, "chosen", chosen)
    return fit(rows, chosen), chosen


def metrics(rows, model, rate):
    y = np.array([r["flag"] == r["target"] for r in rows], dtype=float)

    def target(r, f):
        p = f(r["x"])
        return p if r["target"] == 1 else 1 - p

    base = np.array([target(r, lambda x: hq.sigmoid(x[0])) for r in rows])
    est = np.array([target(r, model.left) for r in rows])
    errors = [round(float(np.mean((p - y) ** 2)), 5) for p in (rate, base, est)]
    print(
        len(y),
        int(y.sum()),
        "brier(rate,140,fit)",
        errors,
        "mean",
        round(float(base.mean()), 4),
        round(float(est.mean()), 4),
    )
    for cutoff in (0.05, 0.1, 0.2):
        low = est <= cutoff
        print(
            cutoff, int(low.sum()), int(y[low].sum()), round(float(est[low].sum()), 2)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.rows.open() as f:
        rows = list(map(json.loads, f))
    if len({tuple(r["key"]) for r in rows}) != len(rows) or {
        r["key"][0] for r in rows
    } != set(data.TRAIN + data.HOLD):
        p.error("expected distinct roles and all batches")
    tr = [r for r in rows if r["key"][0] in data.TRAIN]
    model, k = train(tr)
    with args.output.open("x") as out:
        print(
            json.dumps(
                {"train": data.TRAIN, "penalty": k, "weights": model.weights},
                separators=(",", ":"),
            ),
            file=out,
        )
    rate = sum(r["flag"] == r["target"] for r in tr) / len(tr)
    for groups in (data.TRAIN, data.HOLD):
        print(groups)
        metrics([r for r in rows if r["key"][0] in groups], model, rate)
