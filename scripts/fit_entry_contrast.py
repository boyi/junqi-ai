"""Fit the paired value and battle probabilities on separate game splits."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from junqi.models.contrast import SAMPLES, WIDTH, ContrastValue
from junqi.search.commitment import MIN_GAIN
from junqi.training.storage import records


def data(folders, split, objective):
    rows = [r for root in folders for r in records(root / (split + ".jsonl"))]
    if not rows:
        raise ValueError("no paired examples")
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    gain = torch.tensor([r[objective]["gain"] for r in rows], dtype=torch.float32)
    y = torch.tensor([r[objective]["reply"] for r in rows])
    if (
        x.shape != (len(rows), 2 * SAMPLES, WIDTH)
        or not ((x >= 0) & (x <= 1)).all()
        or not (x[:, :, :8].reshape(-1, 4).sum(-1) == 1).all()
        or not (x[:, :, 8].sum(-1) == SAMPLES).all()
        or y.shape != (len(rows), 2)
        or y.dtype != torch.int64
        or not ((y >= 0) & (y < 4)).all()
        or gain.shape != (len(rows),)
        or not (gain.abs() <= 1).all()
    ):
        raise ValueError("invalid paired example")
    return x, gain, F.one_hot(y, 4).float()


def losses(net, sample):
    x, gain, y = sample
    value, reply = net(x)
    return F.mse_loss(value, gain), (reply - y).square().sum(-1).mean()


@torch.no_grad()
def report(net, sample):
    x, gain, y = sample
    mse, brier = losses(net, sample)
    value, reply = net(x)
    selected = value > MIN_GAIN
    delta = gain[selected]
    return {
        "n": len(x),
        "mse": mse.item(),
        "brier": brier.item(),
        "mean": value.mean().item(),
        "actual": gain.mean().item(),
        "predicted_hold": reply[:, 0, 3].sum().item(),
        "held": y[:, 0, 3].sum().item(),
        "changed": len(delta),
        "better": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
        "points": delta.sum().item(),
    }


def fit(train, valid):
    net = ContrastValue()
    opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.05)
    best = float("inf")
    chosen = None
    for i in range(120):
        opt.zero_grad()
        mse, brier = losses(net, train)
        penalty = sum(t.square().sum() for t in net.parameters())
        loss = mse + 0.25 * brier + 0.002 * penalty
        loss.backward()
        opt.step()
        with torch.no_grad():
            mse, brier = losses(net, valid)
            error = (mse + 0.25 * brier).item()
        if error < best:
            best = error
            chosen = i + 1, {k: v.clone() for k, v in net.state_dict().items()}
    if chosen is None:
        raise ValueError("no finite validation score")
    epoch, state = chosen
    net.load_state_dict(state)
    return net.eval(), epoch


def run(folders, out, fast):
    torch.set_num_threads(1)
    objective = "fast" if fast else "full"
    net, epoch = fit(*(data(folders, s, objective) for s in ("train", "valid")))
    with out.open("xb") as stream:
        torch.save(net.state_dict(), stream)
    print(objective, epoch)
    for root in folders:
        for label in ["full", "fast"]:
            print(root, label, json.dumps(report(net, data([root], "valid", label))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--fast", action="store_true")
    run(**vars(p.parse_args()))
