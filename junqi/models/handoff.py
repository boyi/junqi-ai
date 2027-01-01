"""A small regularized advantage function trained on matched full-game scores."""

from math import fsum, isfinite

import numpy as np

STATIC = ("last", "rank", "direct", "depth", "low", "strong")
FULL = (
    *STATIC,
    "stay",
    "follow",
    "win",
    "hold",
    "counter",
    "race",
    "value4",
    "value12",
)
MODELS = {
    "static": ("fast", STATIC),
    "fast": ("fast", FULL),
    "search": ("search", FULL),
}
POLICIES = ("all", "hold", "critic", *MODELS, "agreement")


def vector(features, name):
    mode, columns = MODELS[name]
    x = [float(features[mode][key]) for key in columns]
    if not all(isfinite(t) for t in x):
        raise ValueError("non-finite input")
    return x


def fit(examples):
    """One signed return per decision. No post-move labels enter the features."""
    if not examples:
        raise ValueError("no training decisions")
    y = np.asarray([delta for _, delta in examples], dtype=np.float64)
    if not np.isfinite(y).all() or np.any(np.abs(y) > 1):
        raise ValueError("invalid score difference")
    result = {}
    for name in MODELS:
        a = np.asarray([vector(x, name) for x, _ in examples])
        center = a.mean(0)
        scale = np.maximum(0.1, a.std(0))
        z = (a - center) / scale
        # Average squared error plus unit L2 penalty. Never penalize the intercept.
        weights = np.linalg.solve(
            z.T @ z + len(y) * np.eye(z.shape[1]), z.T @ (y - y.mean())
        )
        result[name] = {
            "center": center.tolist(),
            "scale": scale.tolist(),
            "bias": float(y.mean()),
            "weights": weights.tolist(),
        }
    return result


def predict(heads, features, name):
    h = heads[name]
    return h["bias"] + fsum(
        w * (a - m) / s
        for a, m, s, w in zip(
            vector(features, name), h["center"], h["scale"], h["weights"], strict=True
        )
    )


def decisions(heads, features):
    learned = {name: predict(heads, features, name) > 0 for name in MODELS}
    return {
        "all": True,
        "hold": features["search"]["hold"] >= 0.5,
        "critic": features["search"]["value12"] > 0,
        **learned,
        "agreement": learned["fast"] and learned["search"],
    }
