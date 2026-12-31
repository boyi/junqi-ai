"""Entropy-regularized game against opening readers. Only training halves enter."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.formation_pool import ARMS
from scripts.formation_arena import READERS, scenarios


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def features(armies):
    """Cell-wise rank frequencies, and counts of exposed duties."""
    prob = np.stack([(armies == r).mean(1) for r in range(1, 13)], axis=2)
    shield = np.argmax(armies == 12, axis=2)
    near = np.take_along_axis(armies, shield[..., None] + [-5, -1, 1], axis=2)
    guards = (near == 11).sum(2).mean(1)
    exposed = prob[:, :5, 0].sum(1) + prob[:, 5:10, 9].sum(1)
    return prob.reshape(len(armies), -1), guards + 0.5 * exposed


def fit(values, armies, penalty):
    score = values.mean((2, 3))
    x, exposure = features(armies)
    gram = x @ x.T
    logits = np.zeros(len(ARMS))
    for _ in range(1600):
        p = softmax(logits)
        worst = softmax(-(p @ score) / 0.01)
        gain = score @ worst - penalty * (2 * gram @ p + exposure)
        logits += 0.5 * (gain - 0.012 * logits)
    exact = softmax(logits) * 100
    n = np.floor(exact).astype(int)
    n[np.argsort(n - exact, kind="stable")[: 100 - n.sum()]] += 1
    return [[*arm, int(w)] for arm, w in zip(ARMS, n, strict=True) if w]


def candidates(data):
    if (
        data["arms"].tolist() != [list(a) for a in ARMS]
        or tuple(data["readers"]) != READERS
    ):
        raise ValueError("incompatible training matrix")
    values = data["values"]
    if (
        values.ndim != 4
        or values.shape[:2] != (len(ARMS), len(READERS))
        or not values.shape[2]
        or values.shape[3] != 2
        or not np.isin(values, [0.0, 0.5, 1.0]).all()
    ):
        raise ValueError("invalid scores")
    _, _, expected = scenarios(int(data["seed"]), values.shape[2])
    if not np.array_equal(data["armies"], expected):
        raise ValueError("expected the original training armies")
    return {
        f"p{k}": fit(data["values"], data["armies"], k / 100)
        for k in (0, 2, 3, 4, 5, 10)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("matrix", type=Path)
    args = p.parse_args()
    with np.load(args.matrix) as data:
        print(json.dumps(candidates(data)))
