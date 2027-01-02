"""Assess action selection before the archived referee's scored continuation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.models import delta209 as model
from scripts import fit210


def summarize(groups, old, actual, scores):
    # The original candidate was chosen before obtaining the referee labels.
    y = actual[:, 0]
    _, index = np.unique(groups, return_inverse=True)
    n = index.max() + 1
    draws = np.random.default_rng(210).integers(n, size=(10000, n))
    denom = np.bincount(index)[draws].sum(1)
    played = actual[:, 2] + old * y
    print(
        json.dumps(
            {
                "rows": len(y),
                "groups": int(n),
                "played": played.mean(),
                "nonzero": int(np.sum(y != 0)),
            }
        )
    )
    for name, score in scores.items():
        orientation = 1 - 2 * old
        stats = {}
        for margin in (0, 0.025, 0.05, 0.1):
            switch = ((score >= 0) != old) & (np.abs(score) >= margin)
            adv = switch * orientation * y
            diff = np.bincount(index, weights=adv)[draws].sum(1) / denom
            stats[margin] = [
                int(switch.sum()),
                int((adv > 0).sum()),
                int((adv < 0).sum()),
                *[
                    round(x * 100, 3)
                    for x in (adv.mean(), *np.quantile(diff, [0.025, 0.975]))
                ],
            ]
        print(
            json.dumps(
                {
                    "model": name,
                    "mse": float(np.mean((score - y) ** 2)),
                    "correct": int((score * y > 0).sum()),
                    "effects": stats,
                }
            )
        )


@torch.no_grad()
def report(path, folder, joint, held):
    d, _, val, test = fit210.read(path)
    mask = test if held else val
    x = torch.from_numpy(d["x"][mask])
    scores = {"209": model.predict(model.load(joint), x[:, : model.WIDTH]).numpy()}
    for name, (_, width, _) in fit210.VARIANTS.items():
        nets = fit210.load(folder / (name + ".pt"), width)
        scores[name] = model.predict(nets, x[:, :width]).numpy()
    summarize(d["keys"][mask, 0] // 4, d["old"][mask], d["y"][mask], scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("table", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("joint", type=Path)
    p.add_argument("--held", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    report(a.table, a.folder, a.joint, a.held)
