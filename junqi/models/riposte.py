"""Learn the risk of losing an officer on the opponent's next turn."""

from math import exp, fsum, isfinite

import numpy as np

TRAIN = ("163", "163b", "164", "165", "166")
CHECK = ("167", "167b")
HEADS = ("bad", "same", "other")
PENALTY = 20.0


def possible(x, label):
    if label not in HEADS:
        raise ValueError("unknown response")
    return bool(x["away_n"] if label == "other" else x["same_n"]) and (
        x["low"] > 0 if label == "bad" else x["win"] > 0
    )


def vector(x, names):
    a = [float(x[name]) for name in names]
    if not all(map(isfinite, a)):
        raise ValueError("invalid features")
    return a


def solve(x, y):
    """Regularized logistic likelihood. The intercept is not penalized."""
    if len(set(y)) < 2 or not all(0 <= a <= 1 for a in y):
        raise ValueError("need both classes")
    a = np.asarray(x, dtype=np.float64)
    center = a.mean(0)
    scale = np.maximum(0.1, a.std(0))
    z = np.column_stack([np.ones(len(y)), (a - center) / scale])
    w = np.zeros(z.shape[1])
    penalty = np.full(len(w), PENALTY)
    penalty[0] = 0
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -50, 50)))
        grad = z.T @ (p - y) + penalty * w
        h = z.T @ ((p * (1 - p))[:, None] * z) + np.diag(penalty)
        step = np.linalg.solve(h, grad)
        w -= step
        if abs(step).max() < 1.0e-8:
            break
    else:
        raise ValueError("did not converge")
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "bias": float(w[0]),
        "weights": w[1:].tolist(),
    }


def fit(rows, *, recent=True):
    if not rows or any(name not in TRAIN for name, _, _ in rows):
        raise ValueError("invalid training groups")
    names = sorted(k for k in rows[0][1] if recent or "_last" not in k)
    out = {"names": names}
    for label in HEADS:
        inputs = []
        targets = []
        for _, x, y in rows:
            if possible(x, label):
                inputs.append(vector(x, names))
                targets.append(int(y[label]))
            elif y[label]:
                raise ValueError("positive label outside support")
        out[label] = solve(inputs, targets)
    return out


def predict(model, x, label="bad"):
    if not possible(x, label):
        return 0.0
    return probability(model[label], vector(x, model["names"]))


def probability(h, values):
    z = h["bias"] + fsum(
        (a - m) / s * w
        for a, m, s, w in zip(
            values, h["center"], h["scale"], h["weights"], strict=True
        )
    )
    if not isfinite(z):
        raise ValueError("invalid coefficients")
    return 1 / (1 + exp(-max(-50, min(z, 50))))
