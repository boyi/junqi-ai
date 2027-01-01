"""Pool two paired rollouts without rewarding a worse prediction."""

from dataclasses import dataclass

import numpy as np

from junqi.models.outlast import MARGIN
from junqi.search import paired_reserve as paired

MODES = ("fast", "searched", "agree", "calibrated")


def features(gains):
    x = np.asarray(gains, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.all(np.abs(x) <= 1):
        raise ValueError("invalid paired features")
    return np.column_stack([np.ones(len(x)), x])


def fit(gains, targets):
    """Small ridge fit with two nonnegative slopes. Evaluate every active set."""
    x = features(gains)
    y = np.asarray(targets, dtype=float)
    if y.shape != (len(x),) or not np.all(np.abs(y) <= 1):
        raise ValueError("invalid paired labels")
    candidates = []
    for columns in ([0], [0, 1], [0, 2], [0, 1, 2]):
        a = x[:, columns]
        w = np.zeros(3)
        w[columns] = np.linalg.solve(a.T @ a + np.eye(len(columns)), a.T @ y)
        if np.all(w[1:] >= 0):
            candidates.append(w)
    return min(candidates, key=lambda w: np.sum((x @ w - y) ** 2) + w @ w)


def predict(gains, weights):
    w = np.asarray(weights, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all() or (w[1:] < 0).any():
        raise ValueError("invalid calibration")
    return features(gains) @ w


def decide(mode, fast, searched, weights=None):
    if mode == "fast":
        return fast > MARGIN
    if mode == "searched":
        return searched > MARGIN
    if mode == "agree":
        return min(fast, searched) > MARGIN
    if mode != "calibrated":
        raise ValueError("unknown paired decision")
    return bool(predict([(fast, searched)], weights)[0] > MARGIN)


def exposed(searched):
    """Secondary rule. A tie suffices only if half the samples lose mobility."""
    return searched[0] >= 0 and searched[3] >= 0.5


@dataclass
class Gate:
    nets: object
    mode: str = "searched"
    weights: object = None

    def __call__(self, actor, v, q):
        if self.mode in ("searched", "exposed"):
            depths = (paired.DEPTH,)
        elif self.mode == "fast":
            depths = (0,)
        else:
            depths = (0, paired.DEPTH)
        records = paired.simulate(actor, self.nets, v, q, depths=depths)
        if self.mode == "exposed":
            return exposed(paired.stats(records[paired.DEPTH]))
        scores = {k: paired.stats(rows)[0] for k, rows in records.items()}
        return decide(self.mode, scores.get(0), scores.get(paired.DEPTH), self.weights)
