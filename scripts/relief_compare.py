"""Contrast learned policies on the same games, with both initiatives resampled together."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import relief_report as report
from scripts.rival_blocks import blocks


def error_interval(ids, differences, width, games):
    """Resample whole layouts, weighting each observed decision equally."""
    if not len(ids) or games % width:
        raise ValueError("expected decisions in complete blocks")
    n = games // width
    count = np.bincount(ids // width, minlength=n)
    sums = np.bincount(ids // width, weights=differences, minlength=n)
    rng = np.random.default_rng(12711)
    samples = []
    for _ in range(100):
        idx = rng.integers(n, size=(100, n))
        denom = count[idx].sum(1)
        # An all-empty resample has no conditional error rate.
        valid = denom > 0
        samples.append(sums[idx].sum(1)[valid] / denom[valid])
    return np.quantile(np.concatenate(samples), [0.025, 0.975])


@torch.no_grad()
def compare(folder, splits):
    fast = [s in report.fit.POOLS for s in splits]
    if len(set(fast)) != 1 or len(set(splits)) != len(splits):
        raise ValueError("incompatible or repeated splits")
    rows = [r for s in splits for r in report.fit.read(folder, s)]
    if not fast[0]:
        blocks([(r["group"], r["game"]) for r in rows])
    ids = np.array([i for i, r in enumerate(rows) if "x" in r])
    x, y, event = report.fit.batch(rows)
    base = np.array([r["base"] for r in rows])
    results = {"base": base}
    selected = {}
    for name, use, _ in report.decisions(folder, x):
        chosen = base.copy()
        chosen[ids] = report.outcomes(y, use).numpy()
        results[name] = chosen
        selected[name] = use
    width = 2 if fast[0] else 4
    print("games", len(base), "pairs", len(ids))
    for name, out in results.items():
        print(
            name,
            [(out == v).sum().item() for v in (1, 0.5, 0)],
            report.summary(out, base, width) if name != "base" else "",
        )
    for a, b in (
        ("cover", "direct"),
        ("conditional", "direct"),
        ("conditional", "all"),
        ("uncovered", "high"),
    ):
        print(
            a,
            "minus",
            b,
            int((selected[a] != selected[b]).sum()),
            report.summary(results[a], results[b], width),
        )
    p = x[:, -4:]
    net = report.model.load(folder, "conditional")
    _, conditional, logits = net(x)
    learned = logits.softmax(1)
    # Diagnostic only. Keep the value heads, remove the frequency correction
    # learned on plain games, and integrate against the searched opponent.
    raw = (p[:, :, None] * conditional).sum(1)
    adjust = raw.diff(dim=1).flatten() > report.model.MARGIN
    shifted = base.copy()
    shifted[ids] = report.outcomes(y, adjust).numpy()
    print("original prior", int(adjust.sum()), report.summary(shifted, base, width))
    print(
        "prior minus adapted",
        int((adjust != selected["conditional"]).sum()),
        report.summary(shifted, results["conditional"], width),
    )
    target = torch.nn.functional.one_hot(event, 4)
    errors = {}
    for name, pr in (("prior", p), ("adapted", learned)):
        errors[name] = (pr - target).square().sum(1).numpy()
        brier = float(errors[name].mean())
        print(name, "Brier", round(brier, 5), "mean", pr.mean(0).numpy().round(4))
    delta = errors["adapted"] - errors["prior"]
    interval = error_interval(ids, delta, width, len(rows))
    print("Brier adapted minus prior", delta.mean().round(5), interval.round(5))
    print(
        "observed", (torch.bincount(event, minlength=4) / len(event)).numpy().round(4)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+")
    torch.set_num_threads(1)
    compare(**vars(p.parse_args()))
