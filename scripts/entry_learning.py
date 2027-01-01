"""Fit paired returns with and without the short-horizon auxiliary tasks."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from junqi.models.entry_value import Model
from scripts import entry_pairs as pairs


def read(folder, mode, split):
    quiet = mode == "early"
    rows = []
    path = folder / f"{mode}-{split}.jsonl"
    with path.open() as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r["game"] != i:
                raise ValueError("out of order game")
            if "at" in r and (
                r["quiet"] != quiet or r["base"] != r["wait" if quiet else "direct"][0]
            ):
                raise ValueError("wrong direction")
            rows.append(r)
    if len(rows) != pairs.POOLS[split][1] * 2:
        raise ValueError("incomplete sample")
    return rows


def labels(r):
    d, w = r["direct"], r["wait"]
    if d[2] > d[1]:
        raise ValueError("recapture without clearance")
    return [d[0], w[0], d[1], d[2], d[3], w[3]]


def batch(folder, split):
    rows = []
    for mode in ("early", "delay"):
        rows.extend(r for r in read(folder, mode, split) if "at" in r)
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    y = torch.tensor([labels(r) for r in rows], dtype=torch.float32)
    weights = torch.tensor([3.0 if r["quiet"] else 1.0 for r in rows])
    return x, y, weights


def loss(pred, y, w, joint):
    err = pred - y
    value = err[:, :2].square().mean(1) + 2 * (err[:, 0] - err[:, 1]).square()
    if joint:
        value = value + 2 * err[:, 2:].square().mean(1)
    return (w * value).sum() / w.sum()


def train(train_data, dev, joint):
    torch.manual_seed(143)
    x, y, weights = train_data
    model = Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    best = float("inf")
    dev_x, dev_y, dev_w = dev
    for epoch in range(1, 41):
        for ids in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            error = loss(model(x[ids]), y[ids], weights[ids], joint)
            error.backward()
            opt.step()
        with torch.no_grad():
            score = loss(model(dev_x), dev_y, dev_w, False).item()
            if score < best:
                selected, best, step = deepcopy(model), score, epoch
    print("joint" if joint else "scores", step, best)
    return selected.eval()


def evaluate(rows, net):
    """Direct and waiting trajectories were generated at the same public prefix."""
    hits = [r for r in rows if "at" in r]
    y = np.asarray([labels(r) for r in hits])
    with torch.no_grad():
        pred = net(torch.tensor([r["x"] for r in hits], dtype=torch.float32)).numpy()
    gap = pred[:, 0] - pred[:, 1]
    actual = y[:, 0] - y[:, 1]
    print(len(hits), "targets", y.mean(0).round(5))
    print(
        "errors",
        ((pred - y) ** 2).mean(0).round(5),
        "gap",
        np.mean((gap - actual) ** 2).round(5),
    )
    return y, pred


def run(folder, output):
    torch.set_num_threads(1)
    t = batch(folder, "train")
    d = batch(folder, "dev")
    print(len(t[0]), len(d[0]))
    for joint, name in ((False, "scores"), (True, "joint")):
        net = train(t, d, joint)
        for mode in ("early", "delay"):
            evaluate(read(folder, mode, "dev"), net)
        with (output / f"{name}.pt").open("xb") as f:
            torch.save(net.state_dict(), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
