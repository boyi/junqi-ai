"""Calibrate matched returns by source, keeping the source army out of decision features."""

import argparse
from pathlib import Path

import torch

from junqi.models.matched_value import ALL, SEEDS, WIDTHS, signals, summarize, validate
from junqi.search.matched import DRAWS, gain
from junqi.training.storage import records
from scripts.afterstate_pairs import load
from scripts.fit_clearance import PENALTIES, folds, ridge
from scripts.fit_clearance import samples as original
from scripts.fit_intent import samples as checked
from scripts.matched_rows import LABEL_SEEDS
from scripts.search_arena import identical


def panel(groups, seeds):
    if tuple(g["seed"] for g in groups) != seeds:
        raise ValueError("wrong simulation stream")
    if any(len(g["pairs"]) != DRAWS or len(g["boards"]) != DRAWS for g in groups):
        raise ValueError("incomplete sample")
    return [pair for g in groups for pair in g["pairs"]]


def public_features(x, p, q):
    # The simulated boards are evidence for replay only. The features never
    # reference the original army, simulated ranks, labels or later replies.
    if not (
        p["key"] == q["key"]
        and p["old"] == q["old"]
        and p["move"] == q["stage"]
        and p["target"] == q["target"]
    ):
        raise ValueError("misaligned public data")
    return (
        tuple(x)
        + tuple(p["features"])
        + signals(p["old"], p["move"], p["branches"])
        + summarize(panel(q["inputs"], SEEDS))
    )


def samples(folder, split):
    # Verify terminal scores and the original policy choices before joining.
    _, scores, _, ids = checked(folder, split)
    features, y, sources = original(folder, split)
    if (
        not torch.equal(scores.double(), y)
        or sources != ids
        or set(SEEDS) & set(LABEL_SEEDS)
    ):
        raise ValueError("inconsistent source data")
    rows = []
    noise = []
    forecast = records(folder / f"{split}-intent.jsonl")
    public = records(folder / f"{split}-public.jsonl")
    labels = records(folder / f"{split}-labels.jsonl")
    for x, p, q, z in zip(features.tolist(), forecast, public, labels, strict=True):
        if z["key"] != p["key"]:
            raise ValueError("wrong correction label")
        rows.append(public_features(x, p, q))
        noise.append(gain([z["observed"]]) - gain(panel(z["simulated"], LABEL_SEEDS)))
    X = torch.tensor(rows, dtype=torch.float64)
    if X.shape != (len(y), len(ALL)) or not torch.isfinite(X).all():
        raise ValueError("invalid input")
    return X, y, torch.tensor(noise, dtype=torch.float64), sources


def corrected(y, z):
    centered = z - z.mean()
    var = centered.square().sum()
    rate = float(((y - y.mean()) @ centered / var).clamp(0, 1)) if var > 0 else 0.0
    return y - rate * z, rate


def adjust(tag, y, z):
    return corrected(y, z) if tag == "086" else (y, 0.0)


def estimates(tag, data):
    x, y, z, sources = data
    x = x[:, : WIDTHS[tag]]
    groups = list(folds(sources))
    if len(groups) != 4:
        raise ValueError("need four source folds")
    results = []
    for penalty in PENALTIES:
        pred = torch.empty_like(y)
        group = []
        for held in groups:
            target, _ = adjust(tag, y[~held], z[~held])
            w = ridge(x[~held], target, penalty)
            pred[held] = x[held] @ w
            group.append(w.tolist())
        mse = float((pred - y).square().mean())
        results.append((mse, penalty, pred, group))
    err, penalty, pred, group = min(results, key=lambda a: a[:2])
    target, rate = adjust(tag, y, z)
    state = [ridge(x, target, penalty).tolist(), *group]
    print(
        tag,
        "fit",
        len(y),
        "coefficient",
        round(rate, 6),
        "penalty",
        penalty,
        "mse",
        round(err, 6),
        "label_var",
        round(float(target.var()), 6),
        "gain",
        float(y[pred > 0].sum()),
    )
    return state


def report(state, data):
    x, y, z, _ = data
    print(
        "validation", len(y), "net", float(y.sum()), "delta", round(float(z.mean()), 5)
    )
    for tag, group in state.items():
        pred = x[:, : WIDTHS[tag]] @ torch.tensor(group, dtype=x.dtype).T
        use = pred.min(1).values > 0
        print(
            tag,
            "mse",
            round(float((pred[:, 0] - y).square().mean()), 6),
            "all_positive",
            int(use.sum()),
            "single_positive",
            int((pred[:, 0] > 0).sum()),
            "improve",
            int((y[use] > 0).sum()),
            "drops",
            int((y[use] < 0).sum()),
            "net",
            float(y[use].sum()),
        )
    use = x[:, -4] > x[:, -5]
    print("086M", int(use.sum()), float(y[use].sum()))


def run(folder, output, verify, holdout):
    torch.set_num_threads(1)
    data = samples(folder, "fit")
    state = {tag: estimates(tag, data) for tag in WIDTHS}
    validate(state)
    if verify:
        if not identical(load(output), state):
            raise ValueError("fitted parameters changed")
    else:
        with output.open("xb") as f:
            torch.save(state, f)
    if holdout:
        test = samples(folder, "valid")
        if set(data[-1]) & set(test[-1]):
            raise ValueError("training source in validation")
        report(state, test)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--holdout", action="store_true")
    run(**vars(p.parse_args()))
