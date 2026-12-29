"""Fit one-action terminal advantages. Hold out entire source collections together."""

import argparse
from pathlib import Path

import torch

from junqi.models.clearance_value import BASE, COST, NAMES, validate
from junqi.training.storage import records
from scripts.afterstate_pairs import load

PENALTIES = (0.03, 0.10, 0.30, 1.0, 3.0)
WIDTHS = (len(BASE), len(BASE) + len(COST), len(NAMES))


def samples(folder, part):
    xx = []
    yy = []
    sources = []
    seen = set()
    features = records(folder / f"{part}-x.jsonl")
    rewards = records(folder / f"{part}.jsonl")
    for x, z in zip(features, rewards, strict=True):
        key = tuple(z["key"])
        if (
            len(key) != 4
            or key in seen
            or any(x[k] != z[k] for k in ("key", "side", "target", "move", "blocked"))
        ):
            raise ValueError("misaligned training pairs")
        seen.add(key)
        if x["blocked"]:
            if "features" in x or "line" in z:
                raise ValueError("protected pair has a label")
            continue
        row = x["features"]
        line = z["line"]
        if (
            len(row) != len(NAMES)
            or row[0] != 1.0
            or row[1] < 0
            or not line["events"]
            or line["events"][0][:4] != [0, *x["move"], 0]
            or z["base"] not in (0, 0.5, 1)
            or line["score"] not in (0, 0.5, 1)
        ):
            raise ValueError("invalid paired continuation")
        sources.append(key[0])
        xx.append(row)
        yy.append(line["score"] - z["base"])
    x = torch.tensor(xx, dtype=torch.float64)
    if not xx or not torch.isfinite(x).all():
        raise ValueError("missing or nonfinite samples")
    return x, torch.tensor(yy, dtype=torch.float64), sources


def ridge(x, y, penalty):
    # Scale on this training split only. The floor limits the leverage of rare events.
    mean = x[:, 1:].mean(0)
    scale = x[:, 1:].std(0, unbiased=False).clamp_min(0.15)
    design = (x[:, 1:] - mean) / scale
    gram = design.T @ design
    gram.diagonal().add_(len(y) * penalty)
    w = torch.linalg.solve(gram, design.T @ (y - y.mean())) / scale
    return torch.cat([(y.mean() - mean @ w).view(1), w])


def folds(sources):
    if len(set(sources)) < 2:
        raise ValueError("need independent training sources")
    for name in sorted(set(sources)):
        yield torch.tensor([s == name for s in sources])


def crossfit(x, y, sources):
    trials = []
    for penalty in PENALTIES:
        est = torch.empty_like(y)
        for held in folds(sources):
            w = ridge(x[~held], y[~held], penalty)
            est[held] = x[held] @ w
        trials.append((float((est - y).square().mean()), penalty, est))
    _, penalty, est = min(trials, key=lambda z: z[0])
    return penalty, est, ridge(x, y, penalty)


def report(label, y, mask):
    gains = y[mask]
    print(
        label,
        len(gains),
        int((gains > 0).sum()),
        int((gains < 0).sum()),
        float(gains.sum()),
    )


def run(folder, output, verify, holdout):
    torch.set_num_threads(1)
    x, y, sources = samples(folder, "fit")
    print("fit", len(y), sorted(set(sources)))
    candidates = []
    for width in WIDTHS:
        penalty, est, w = crossfit(x[:, :width], y, sources)
        print("crossfit", width, penalty, round(float((est - y).square().mean()), 7))
        report("positive", y, est > 0)
        candidates.append(w)
    weights = list(validate(candidates[-1].tolist()))
    print("coefficients", dict(zip(NAMES, weights, strict=True)))
    if verify:
        if load(output) != weights:
            raise ValueError("weights differ")
    else:
        with output.open("xb") as f:
            torch.save(weights, f)
    if holdout:
        v, z, names = samples(folder, "valid")
        if set(names) & set(sources):
            raise ValueError("overlapping holdout")
        print("valid", len(z), sorted(set(names)))
        report("all", z, torch.ones_like(z, dtype=torch.bool))
        report("mine>=.75", z, v[:, 1] >= 0.5)
        for w in candidates:
            pred = v[:, : len(w)] @ w
            print("mse", len(w), round(float((pred - z).square().mean()), 7))
            report("positive", z, pred > 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--holdout", action="store_true")
    run(**vars(p.parse_args()))
