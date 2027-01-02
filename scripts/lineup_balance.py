"""Learn a per-square cost for predictable bombs and engineers from synthetic slates."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.models.lineup import RANKS, Balanced
from scripts import lineup_fit as fit
from scripts import lineup_match as match

SEED = 17703
SAMPLES = 512
LIMIT = 0.45


def prices(halves, scores):
    """Projected dual ascent. A left/right file pair shares a single price."""
    b = np.asarray(halves)
    if b.shape != (*scores.shape, 30) or not scores.size:
        raise ValueError("bad slate dimensions")
    x = np.stack([b == r for r in RANKS], axis=2)
    rows = np.arange(len(b))
    cost = np.zeros((len(RANKS), 30))
    adjusted = scores / fit.SCALE
    best = None
    for t in range(256):
        values = adjusted - (x * cost).sum(axis=(2, 3))
        ids = values.argmax(axis=1)
        dual = values[rows, ids].mean() + LIMIT * cost.sum()
        if best is None or dual < best[0]:
            best = dual, cost.copy()
        freq = x[rows, ids].mean(axis=0)
        mirror = freq.reshape(len(RANKS), 6, 5)[:, :, ::-1].reshape(freq.shape)
        cost = np.maximum(
            0, cost + 0.08 / np.sqrt(t + 1) * ((freq + mirror) / 2 - LIMIT)
        )
    return np.rint(best[1] * fit.SCALE).astype(int).tolist()


def calibrate(model):
    slates = list(match.slates(SEED, SAMPLES, "train"))
    scores = np.array([[model(a) for a in slate] for slate in slates])
    return prices(slates, scores)


def load(model, path):
    obj = json.loads(path.read_text())
    cost = obj["cost"]
    if (
        obj["seed"] != SEED
        or obj["weights"] != list(model.weights)
        or len(cost) != len(RANKS)
    ):
        raise ValueError("unexpected price table")
    return Balanced(model, tuple(map(tuple, cost)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    model = fit.load(a.model)
    cost = calibrate(model)
    print(
        "prices",
        [
            (r, i, v)
            for r, row in zip(RANKS, cost, strict=True)
            for i, v in enumerate(row)
            if v
        ],
    )
    with a.output.open("x") as out:
        json.dump({"cost": cost, "seed": SEED, "weights": model.weights}, out)
    load(model, a.output)
