"""Transfer the frozen 125 encoder to paired returns from a search player."""

import json
from math import sqrt
from pathlib import Path

import numpy as np
import torch

from junqi.models.regroup import WIDTH, restore

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "configs/continuation126.json"
ENCODER = ROOT / "configs/regroup125.json"
HIDDEN = 12
# Index of rank == bomb in the 125 per-action observation.
BOMB = 26
MODES = ("fast", "searched")


def encoder(path=ENCODER):
    return restore(json.loads(path.read_text())).value[:-1].double().eval()


@torch.no_grad()
def differences(net, pairs):
    """Return canonical alternative-minus-bomb embeddings and original direction."""
    x = torch.as_tensor(pairs, dtype=torch.float64)
    if x.ndim != 3 or x.shape[1:] != (2, WIDTH) or not x.isfinite().all():
        raise ValueError("invalid action pairs")
    flags = x[:, :, BOMB]
    if not ((flags == 0) | (flags == 1)).all() or not (flags.sum(1) == 1).all():
        raise ValueError("expected one bomb action")
    direction = (flags[:, 0] - flags[:, 1]).numpy()
    a, b = net(x).unbind(1)
    return (b - a).numpy() * direction[:, None], direction


def design(x, center, scale):
    return np.column_stack([np.ones(len(x)), (x - center) / scale / sqrt(HIDDEN)])


def estimate(x, returns):
    """Fit both arms together. Each column uses only its own terminal returns."""
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-6)
    a = design(x, center, scale)
    weights = np.linalg.solve(a.T @ a + 4.0 * np.eye(a.shape[1]), a.T @ returns)
    return center, scale, weights


def coefficients(x, returns):
    if not np.isin(returns, [-1, -0.5, 0, 0.5, 1]).all():
        raise ValueError("invalid paired returns")
    return _regression(x, returns)


def mixture(x, gains, weights):
    """Share one pre-decision distribution across actions and continuation modes."""
    if (
        gains.ndim != 3
        or gains.shape != (len(x), gains.shape[1], 2)
        or gains.shape[1] == 0
        or weights.shape != gains.shape[:2]
        or not np.isin(gains, [-1, -0.5, 0, 0.5, 1]).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("invalid weighted pairs")
    return _regression(x, (gains * weights[..., None]).sum(1))


def _regression(x, returns):
    """Jackknife over decisions, never over individual draws of one decision."""
    if (
        x.ndim != 2
        or x.shape[1] != HIDDEN
        or len(x) < 3
        or returns.shape != (len(x), 2)
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid paired returns")
    center, scale, w = estimate(x, returns)
    samples = []
    for k in range(len(x)):
        mask = np.arange(len(x)) != k
        c, s, b = estimate(x[mask], returns[mask])
        # Express the refitted predictions in the full sample's coordinates.
        b[0] += ((center - c) / s / sqrt(HIDDEN)) @ b[1:]
        b[1:] *= (scale / s)[:, None]
        samples.append(b)
    delta = samples - np.mean(samples, axis=0)
    result = {"center": center.tolist(), "scale": scale.tolist(), "count": len(x)}
    for j, name in enumerate(MODES):
        z = delta[:, :, j]
        cov = (len(x) - 1) / len(x) * (z.T @ z)
        result[name] = {"weights": w[:, j].tolist(), "covariance": cov.tolist()}
    return result


def _array(data, key, shape):
    x = np.asarray(data[key], dtype=float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError("bad " + key)
    return x


class Value:
    """Score two moves before either continuation has been played."""

    def __init__(self, data, mode="searched", *, guarded=False, net=None):
        if mode not in MODES:
            raise ValueError("unknown return source")
        self.center = _array(data, "center", (HIDDEN,))
        self.scale = _array(data, "scale", (HIDDEN,))
        self.w = _array(data[mode], "weights", (HIDDEN + 1,))
        self.cov = _array(data[mode], "covariance", (HIDDEN + 1, HIDDEN + 1))
        if (
            (self.scale <= 0).any()
            or not np.allclose(self.cov, self.cov.T)
            or np.linalg.eigvalsh(self.cov).min() < -1e-8
        ):
            raise ValueError("invalid scale or covariance")
        self.net = encoder() if net is None else net
        self.guarded = guarded

    def score(self, pair):
        diff, sign = differences(self.net, [pair])
        (a,) = design(diff, self.center, self.scale)
        return float(sign[0] * (a @ self.w)), sqrt(max(0.0, float(a @ self.cov @ a)))

    def prefer(self, pair):
        gain, uncertainty = self.score(pair)
        return gain > (uncertainty if self.guarded else 0.0)
