"""Select epoch on separate layouts. Compare the fixed multi-task model and ablations."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from junqi.models.delta209 import SEEDS, WIDTH, Delta, load, predict

EPOCHS = 24


def split(groups):
    if set(groups) != set(range(19)):
        raise ValueError("unexpected archive groups")
    return groups < 14, (groups >= 14) & (groups < 16), groups >= 16


def train(x, y, train_mask, val_mask, aux):
    xv = x[val_mask]
    yv = y[val_mask, 0]
    xt, yt = x[train_mask], y[train_mask]
    weights = torch.tensor(
        [1, 0.2, 0.2, 0.2, 0.2, 0.2, 0.4] if aux else [1, 0, 0, 0, 0, 0, 0]
    )
    models, optimizers = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Delta(x.size(1))
        net.center.copy_(xt.mean(0))
        net.scale.copy_(xt.std(0).clamp_min(0.1))
        models.append(net)
        optimizers.append(
            torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        )
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        for net, opt in zip(models, optimizers, strict=True):
            net.train()
            for idx in torch.randperm(len(xt)).split(128):
                loss = ((net(xt[idx]) - yt[idx]).square() * weights).mean(0).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
        with torch.no_grad():
            pred = torch.stack([net(xv)[:, 0] for net in models]).mean(0)
            mse = (pred - yv).square().mean().item()
        if mse < best:
            best = mse
            selected = (epoch, best, deepcopy(nn.ModuleList(models)))
    return selected


def metrics(pred, y):
    gains = torch.where(pred >= 0, y[:, 0], 0.0)
    changed = y[:, 0] != 0
    return {
        "mse": float((pred - y[:, 0]).square().mean()),
        "correct": int((pred[changed] * y[changed, 0] > 0).sum()),
        "nonzero": int(changed.sum()),
        "cases": len(y),
        "preferred": float((y[:, 2] + gains).mean()),
        "hit": float(y[:, 1].mean()),
        "quiet": float(y[:, 2].mean()),
        "above": int((pred >= 0.125).sum()),
        "below": int((pred <= -0.125).sum()),
    }


def fit(table, out):
    torch.set_num_threads(1)
    data = np.load(table, allow_pickle=False)
    tr, val, test = split(data["group"])
    x, y = map(torch.from_numpy, (data["x"], data["y"]))
    if (
        x.shape != (len(tr), WIDTH)
        or y.shape != (len(tr), 7)
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("invalid features or targets")
    print("rows", int(tr.sum()), int(val.sum()), int(test.sum()))
    reports = {
        "constant": metrics(torch.full_like(y[test, 0], y[tr, 0].mean()), y[test])
    }
    for name in ("direct", "joint"):
        epoch, mse, nets = train(x, y, tr, val, name == "joint")
        path = out / (name + ".pt")
        with path.open("xb") as f:
            torch.save(nets.state_dict(), f)
        with torch.no_grad():
            pred = predict(nets, x[test])
            if not torch.equal(pred, predict(load(path), x[test])):
                raise ValueError("model did not round-trip")
            reports[name] = {
                "epoch": epoch,
                "validation": mse,
                **metrics(pred, y[test]),
            }
    print(json.dumps(reports, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("table", type=Path)
    p.add_argument("models", type=Path)
    a = p.parse_args()
    a.models.mkdir()
    fit(a.table, a.models)
