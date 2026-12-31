"""Fit a conditional reply and a rank correction without using referee fields as inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.response import SIZE, Response, joint, load, possible, predict

SEEDS = (10601, 10611, 10621)


def examples(rows):
    if rows.ndim != 2 or rows.shape[1] != 8 + SIZE or not torch.isfinite(rows).all():
        raise ValueError("invalid response table")
    x = rows[:, 8:]
    rank = rows[:, 6].long() - 1
    hit = rows[:, 7]
    if (
        not ((rank >= 0) & (rank < 10) & (rank + 1 == rows[:, 6])).all()
        or not ((hit == 0) | (hit == 1)).all()
    ):
        raise ValueError("invalid referee fields")
    index = torch.arange(len(rank))
    if not (x[index, rank] > 0).all() or (hit.bool() & ~possible(x)[index, rank]).any():
        raise ValueError("unsupported label")
    return x, rank, hit


def train(rows, seed):
    x, rank, hit = examples(rows)
    if len(x) < 2:
        raise ValueError("not enough actions")
    torch.manual_seed(seed)
    net = Response()
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.05))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(14):
        if epoch == 11:
            opt.param_groups[0]["lr"] = 0.0005
        for k in torch.randperm(len(x)).split(256):
            y, u = net(x[k])
            loss = F.cross_entropy(y, rank[k])
            i = torch.arange(len(k))
            mask = possible(x[k])[i, rank[k]]
            if mask.any():
                loss = loss + F.binary_cross_entropy_with_logits(
                    u[i, rank[k]][mask], hit[k][mask]
                )
            risk = joint(x[k], y, u).sum(1)
            loss = loss + 2 * F.mse_loss(risk, hit[k])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
    return net.state_dict()


def run(source, output, check):
    torch.set_num_threads(1)
    with np.load(source, allow_pickle=False) as table:
        rows = torch.from_numpy(table["rows"])
    if not check:
        if output.exists():
            raise FileExistsError(output)
        states = [train(rows, seed) for seed in SEEDS]
        with output.open("xb") as f:
            torch.save(states, f)
    x, _, y = examples(rows)
    pred = predict(load(output), x)
    print(
        "actions",
        len(x),
        "double",
        int(y.sum()),
        "predicted",
        float(pred.sum()),
        "Brier",
        float((pred - y).square().mean()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
