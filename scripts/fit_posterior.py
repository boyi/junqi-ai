"""Fit two conditional log-linear models and compare with the frozen mine probabilities."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.search.joint import LAYOUTS, MINES
from junqi.search.posterior import WIDTH, logits
from junqi.training.storage import records


def read(path):
    rows = list(records(path))
    invalid = torch.ones(len(rows), len(LAYOUTS), dtype=torch.bool)
    for i, r in enumerate(rows):
        invalid[i, r["support"]] = False
    return (
        torch.tensor([r["x"] for r in rows]),
        invalid,
        torch.tensor([r["label"] for r in rows]),
    ), rows


def fit(data, timing):
    x, invalid, y = data
    if not timing:
        x = x.clone()
        x[:, :, 8:] = 0
    w = torch.zeros(WIDTH + 5, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=70, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = (
            cross_entropy(logits(x, w).masked_fill(invalid, -torch.inf), y)
            + 0.0002 * w.square().sum()
        )
        loss.backward()
        return loss

    opt.step(step)
    return w.detach()


def assess(data, rows, models):
    x, invalid, y = data
    probs = {"original": torch.tensor([r["old"] for r in rows])}
    for name, w in models.items():
        probs[name] = logits(x, w).masked_fill(invalid, -torch.inf).softmax(1) @ MINES
    report = {}
    for broken in (False, True):
        index = [
            (i, j)
            for i, r in enumerate(rows)
            if r["broken"] == broken
            for j in r["targets"]
        ]
        if not index:
            continue
        i, j = zip(*index, strict=True)
        truth = MINES[y[list(i)], list(j)]
        stats = {"targets": len(index), "mines": int(truth.sum())}
        for name, table in probs.items():
            p = table[list(i), list(j)]
            stats[name] = {
                "expected": p.sum().item(),
                "brier": (p - truth).square().mean().item(),
            }
        report["broken" if broken else "possible"] = stats
    return report


def run(path, out):
    torch.set_num_threads(1)
    train, _ = read(path / "train.jsonl")
    models = {
        "uniform": torch.zeros(WIDTH + 5),
        "static": fit(train, False),
        "timed": fit(train, True),
    }
    result = {"weights": models["timed"].tolist(), "train": len(train[0])}
    valid, rows = read(path / "valid.jsonl")
    result.update(valid=len(rows), scores=assess(valid, rows, models))
    with out.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
