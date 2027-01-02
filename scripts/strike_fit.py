"""Learn log-odds corrections on bomb targets. Select on whole training cohorts."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.models import strike
from scripts import strike_rows

RIDGE = (1, 4, 16, 64, 256)


def data(rows):
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float64)
    p = torch.tensor([r["p"] for r in rows], dtype=torch.float64)
    labels = torch.tensor([r["rank"] - 1 for r in rows])
    return (x, p.clamp_min(1e-9).log().masked_fill(p == 0, -torch.inf), labels)


def fit(batch, ridge):
    x, logits, y = batch
    w = torch.zeros((12, x.shape[1]), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            F.cross_entropy(logits + x @ w.T, y, reduction="sum")
            + ridge * w.square().sum() / 2
        )
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def build(rows):
    train = strike_rows.SPLITS["train"]
    if {r["group"] for r in rows} != set(train):
        raise ValueError("expected all training batches only")
    valid = set(train[-2:])
    a = data([r for r in rows if r["group"] not in valid])
    x, logits, y = data([r for r in rows if r["group"] in valid])
    losses = {k: F.cross_entropy(logits + x @ fit(a, k).T, y).item() for k in RIDGE}
    print(
        "valid",
        len(y),
        "original",
        F.cross_entropy(logits, y).item(),
        losses,
        flush=True,
    )
    ridge = min(losses, key=losses.get)
    w = fit(data(rows), ridge)
    return {
        "train": train,
        "ridge": ridge,
        "weights": (w * strike.SCALE).round().long().tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = list(strike_rows.read(a.train, "train"))
    result = build(rows)
    print("fit", len(rows), "penalty", result["ridge"])
    a.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
