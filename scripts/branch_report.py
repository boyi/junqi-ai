"""Score the public policy on natural games and paired hidden replacements."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi.models.branch_value import load
from scripts import branch_fit as fit
from scripts.replan_eval import summary


def describe(net, hits, x, y):
    pred = net(x)
    gap = pred[:, 0] - pred[:, 1]
    delta = y[:, 1] - y[:, 2]
    print(
        "MSE",
        (pred - y[:, 1:]).square().mean(0).numpy().round(5),
        "gap",
        round((gap - delta).square().mean().item(), 6),
    )
    pairs = [
        (r, g > 0) for r, g in zip(hits, gap.tolist(), strict=True) if "extra" in r
    ]
    errors = np.zeros((2, 2))
    flips = 0
    for r, attack in pairs:
        ds = []
        for label, a, w in (r["y"], r["extra"]):
            best = max(a, w)
            errors[int(label != 0)] += (
                best - (a if attack else w),
                best - (a if r["direct"] else w),
            )
            ds.append(a - w)
        flips += int(ds[0] * ds[1] < 0)
    print(
        "pairs",
        len(pairs),
        "opposite",
        flips,
        "regret model/base mine,weak",
        errors.tolist(),
    )
    return gap.tolist()


@torch.no_grad()
def report(folder, split):
    rows = fit.read(folder, split)
    hits = [r for r in rows if "at" in r]
    x, y = fit.batch(rows)
    models = load(folder)
    prob = models["paired"].outcomes(x).softmax(1)
    mine = (y[:, 0] == 0).float()
    print(
        split,
        len(rows),
        len(hits),
        Counter(int(k) for k in y[:, 0]),
        "mine Brier 119 / new",
        *[round((a - mine).square().mean().item(), 6) for a in (x[:, 55], prob[:, 0])],
    )
    base = [r["base"] for r in rows]
    print("base", Counter(base))
    for name, net in models.items():
        print(name)
        gaps = describe(net, hits, x, y)
        scores = base.copy()
        n = Counter()
        for r, gap in zip(hits, gaps, strict=True):
            if not gap or (gap > 0) == r["direct"]:
                continue
            new = r["y"][1 if gap > 0 else 2]
            scores[r["game"]] = new
            key = "attack" if gap > 0 else "wait"
            n[key] += 1
            n[key + "_diff"] += new - r["base"]
        print(Counter(scores), dict(n), summary(scores, base, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=tuple(fit.POOLS))
    args = p.parse_args()
    report(**vars(args))
