"""Fit a regularized action advantage to paired rollouts, not to mine locations."""

import argparse
from pathlib import Path

import torch

from junqi.models.access_return import WIDTH, features, networks
from junqi.training.storage import records
from scripts.access_pairs import cases
from scripts.afterstate_pairs import load
from scripts.fit_access import observations, predict


def fit(dev, rows, model, returns):
    torch.set_num_threads(1)
    data = list(observations(rows))
    nets = networks(load(model))
    ps = predict(nets, data, True)
    held = {k: p.tolist() for (k, _), p in zip(data, ps, strict=True)}
    xx = []
    yy = []
    for job, z in zip(cases(dev, rows), records(returns), strict=True):
        key, _, x = job
        if key != tuple(z["key"]) or list(z["line"]["events"][0][1:3]) != x["alt"]:
            raise ValueError("wrong paired rollout")
        probs = held[(*key, x["j"])]
        xx.append(features(x["x"], probs, x["kind"] == "direct", x["rank"], x["prior"]))
        yy.append(z["line"]["score"] - z["base"])
    if not xx:
        raise ValueError("empty training pairs")
    return ridge(xx, yy)


def ridge(xx, yy):
    x, y = torch.tensor(xx, dtype=torch.float64), torch.tensor(yy, dtype=torch.float64)
    if (
        x.shape != (len(y), WIDTH)
        or not len(y)
        or not torch.isfinite(x).all()
        or not (y.abs() <= 1.0).all()
    ):
        raise ValueError("bad paired samples")
    # Shrink the estimate toward preserving the baseline, including its intercept.
    eye = torch.eye(WIDTH, dtype=x.dtype)
    return torch.linalg.solve(x.T @ x + len(y) * 0.10 * eye, x.T @ y).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("dev", "rows", "model", "returns", "output"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    w = fit(a.dev, a.rows, a.model, a.returns)
    with a.output.open("xb") as f:
        torch.save(w, f)
    print("coefficients", w)
