"""Fit the next-reply loss and eight-ply return together on disjoint layouts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.exposure import WIDTH, load, model, predict


def data(path, start, stop=None):
    with np.load(path, allow_pickle=False) as z:
        x = torch.from_numpy(z["rows"])
        n = int(z["groups"])
    end = n if stop is None else stop
    if (
        not 0 <= start < end <= n
        or x.ndim != 2
        or x.shape[1] != 9 + WIDTH
        or not torch.isfinite(x).all()
        or not ((x[:, 7] == 0) | (x[:, 7] == 1)).all()
        or not ((x[:, 0] >= 0) & (x[:, 0] < n) & (x[:, 0] == x[:, 0].long())).all()
    ):
        raise ValueError("invalid examples or layout split")
    x = x[(x[:, 0] >= start) & (x[:, 0] < end)]
    if not len(x):
        raise ValueError("empty split")
    return x[:, :7].long(), x[:, 7:9], x[:, 9:]


def train(y, x, seed):
    torch.manual_seed(seed)
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    for epoch in range(14):
        if epoch == 10:
            optimizer.param_groups[0]["lr"] = 0.0007
        for i in torch.randperm(len(x)).split(512):
            pred = net(x[i])
            loss = F.binary_cross_entropy_with_logits(
                pred[:, 0], y[i, 0]
            ) + 0.4 * F.mse_loss(pred[:, 1], y[i, 1])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            optimizer.step()
    return net.state_dict()


def run(source, weights, split, check):
    torch.set_num_threads(1)
    if not check:
        if weights.exists():
            raise FileExistsError(weights)
        data(source, split)
        _, y, x = data(source, 0, split)
        print("train", split, len(x), int(y[:, 0].sum()), flush=True)
        states = [train(y, x, k) for k in (1011, 1013, 1019)]
        with weights.open("xb") as f:
            torch.save(states, f)
    _, y, x = data(source, split)
    risk, value = predict(load(weights), x)
    print(
        "test",
        len(x),
        "losses",
        int(y[:, 0].sum()),
        "expected",
        round(float(risk.sum()), 2),
    )
    print(
        "Brier",
        float((risk - y[:, 0]).square().mean()),
        "return MSE",
        float((value - y[:, 1]).square().mean()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--split", type=int, default=7264)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
