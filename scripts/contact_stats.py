"""Resample whole layouts, retaining both seats and every contact in each."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.fit_contact_risk import load_data, measure, predictions


def grouped_interval(groups, delta, n):
    if (
        len(groups) != len(delta)
        or not len(groups)
        or min(groups) < 0
        or max(groups) >= n
    ):
        raise ValueError("invalid layout ids")
    count = np.bincount(groups, minlength=n)
    total = np.bincount(groups, weights=delta, minlength=n)
    rng = np.random.default_rng(417097)
    samples = []
    for _ in range(100):
        indices = rng.integers(0, n, size=(100, n))
        w = count[indices].sum(1)
        ok = w > 0
        samples.extend(total[indices].sum(1)[ok] / w[ok])
    return np.round([np.mean(delta), *np.quantile(samples, [0.025, 0.975])], 6).tolist()


def run(source, weights, start):
    torch.set_num_threads(1)
    k, x, path, y = load_data(source)
    with np.load(source, allow_pickle=False) as z:
        n = int(z["groups"]) - start
    mask = k[:, 0] >= start
    if start < 0 or not mask.any():
        raise ValueError("empty split")
    k, x, path, y = k[mask], x[mask], path[mask], y[mask]
    groups = k[:, 0].numpy() - start
    out = predictions(
        torch.load(weights, map_location="cpu", weights_only=True), x, path
    )
    losses = {}
    for name, p in out.items():
        losses[name] = torch.nn.functional.binary_cross_entropy(
            p.double().clamp(1e-10, 1 - 1e-10), y.double(), reduction="none"
        ).numpy()
        print(name, "all", measure(y, p))
        senior = (k[:, 6] >= 7) & (p >= 0.8)
        print(name, "senior 80%", measure(y[senior], p[senior]))
    for name in ("061", "scale", "static"):
        print(
            "loss track minus",
            name,
            grouped_interval(groups, losses["track"] - losses[name], n),
        )
    for bottom, top in ((0, 0.01), (0.01, 0.2), (0.2, 0.6), (0.6, 0.8), (0.8, 1.01)):
        p = out["track"]
        subset = (p >= bottom) & (p < top)
        if subset.any():
            print(
                "bin",
                bottom,
                int(subset.sum()),
                "mean",
                round(float(p[subset].mean()), 5),
                "frequency",
                round(float(y[subset].mean()), 5),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--start", type=int, default=0)
    run(**vars(p.parse_args()))
