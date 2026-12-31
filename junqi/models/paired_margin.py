"""Learn a signed preference from the final scores of same-board alternatives."""

import numpy as np


def differences(values):
    # Summary, direct, five-ply, thirteen-ply and officer losses.
    # Row 2 is the average of rows 3 and 4 and is deliberately omitted.
    x = np.asarray(values, dtype=np.float64)
    if x.shape[-2:] != (6, 2) or not np.isfinite(x).all():
        raise ValueError("expected two value estimates at a common root")
    return (x[..., 1] - x[..., 0])[..., [0, 1, 3, 4, 5]]


def fit(values, labels, groups):
    """No intercept. Exchanging the two candidates must negate the advantage."""
    x = differences(values)
    y = np.asarray(labels, dtype=np.float64)
    if (
        x.ndim != 2
        or len(x) < 2
        or len(set(groups)) != len(groups)
        or len(groups) != len(x)
        or y.shape != (len(x),)
        or not np.isin(y, [-1, -0.5, 0, 0.5, 1]).all()
    ):
        raise ValueError("expected one score difference per layout")
    rms = np.maximum(np.sqrt((x * x).mean(0)), 1e-6)
    z = x / rms
    weights = np.linalg.solve(z.T @ z + 0.5 * len(y) * np.eye(z.shape[1]), z.T @ y)
    return weights / rms
