"""Paired returns with one observation per game and whole-army bootstrap blocks."""

import argparse
from pathlib import Path

import numpy as np
import torch

from junqi.search import relief
from scripts import relief_fit as fit
from scripts.replan_eval import summary
from scripts.rival_blocks import blocks

model = fit.model


def outcomes(y, accept):
    base, alt = y.unbind(1)
    return torch.where(accept, alt, base)


def decisions(folder, x):
    # All rule baselines act on this same first proposal, not a later fork.
    yield "all", torch.ones(len(x), dtype=torch.bool), None
    yield "high", x[:, 12] >= 0.4, None
    yield "uncovered", relief.uncovered(x), None
    for name in model.MODES:
        net = model.load(folder, name)
        values, _, _ = net(x)
        margin = values.diff(dim=1).flatten()
        yield name, margin > model.MARGIN, margin


@torch.no_grad()
def report(folder, split):
    rows = fit.read(folder, split)
    width = 2 if split in fit.POOLS else 4
    if width == 4:
        blocks([(r["group"], r["game"]) for r in rows])
    base = np.array([r["base"] for r in rows])
    ids = np.array([i for i, r in enumerate(rows) if "x" in r])
    print(
        split,
        len(base),
        len(ids),
        "base WDL",
        [(base == y).sum().item() for y in [1, 0.5, 0]],
    )
    if not len(ids):
        return
    x, y, event = fit.batch(rows)
    changes = y.diff(dim=1).flatten()
    print(
        "observed",
        torch.bincount(event, minlength=4).tolist(),
        "forecast",
        x[:, -4:].sum(0).tolist(),
    )
    print("root MSE", float(changes.square().mean()))
    for name, accept, margin in decisions(folder, x):
        scores = base.copy()
        scores[ids] = outcomes(y, accept).numpy()
        print(name, int(accept.sum()), summary(scores, base, width), flush=True)
        if margin is not None:
            print("MSE", float((margin - changes).square().mean()))
        if name in ("all", "uncovered", "conditional"):
            print(
                "categories",
                [
                    (
                        int((accept & (event == k)).sum()),
                        float(changes[accept & (event == k)].sum()),
                    )
                    for k in range(4)
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    for split in args.splits:
        report(args.folder, split)
