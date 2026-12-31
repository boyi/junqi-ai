"""Fit final score and delayed losses, splitting by complete layouts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.position_net import SEEDS, SIZES, PositionNet, load, predict
from junqi.models.position_value import WIDTH


def data(quiet, contacts):
    chunks = []
    groups = None
    for kind, path in enumerate((quiet, contacts)):
        with np.load(path, allow_pickle=False) as z:
            n = int(z["groups"])
            x = torch.from_numpy(z["rows"])
        if (
            not len(x)
            or x.ndim != 2
            or x.shape[1] != WIDTH + 8
            or not torch.isfinite(x).all()
            or (chunks and n != groups)
            or not ((x[:, 8] == 0) == bool(kind)).all()
        ):
            raise ValueError("mismatched samples")
        chunks.append(x)
        groups = n
    x = torch.cat(chunks)
    if (
        not ((x[:, 0] >= 0) & (x[:, 0] < groups) & (x[:, 0] == x[:, 0].long())).all()
        or not torch.isin(x[:, 6], torch.tensor([0.0, 0.5, 1.0])).all()
        or not ((x[:, 7] >= 0) & (x[:, 7] <= 4)).all()
    ):
        raise ValueError("invalid layout or outcome")
    return groups, x


def train(rows, width, seed):
    torch.manual_seed(seed)
    net = PositionNet(width)
    x = rows[:, 8 : 8 + width].contiguous()
    y = rows[:, 6:8]
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    game = (2 * rows[:, 0] + rows[:, 1]).long()
    weight = torch.bincount(game)[game].float().rsqrt()
    weight /= weight.mean()
    for epoch in range(12):
        if epoch == 9:
            opt.param_groups[0]["lr"] = 0.0006
        for i in torch.randperm(len(x)).split(1024):
            pred = net(x[i])
            score = F.binary_cross_entropy_with_logits(
                pred[:, 0], y[i, 0], reduction="none"
            )
            loss = F.poisson_nll_loss(pred[:, 1], y[i, 1], reduction="none")
            opt.zero_grad()
            ((score + 0.15 * loss) * weight[i]).mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
    return net.state_dict()


def run(quiet, contacts, weights, split, check):
    torch.set_num_threads(1)
    n, rows = data(quiet, contacts)
    if not (0 if check else 1) <= split < n:
        raise ValueError("invalid layout split")
    test = rows[rows[:, 0] >= split]
    if not len(test):
        raise ValueError("empty test")
    if not check:
        if weights.exists():
            raise FileExistsError(weights)
        hist = rows[rows[:, 0] < split]
        if not len(hist):
            raise ValueError("empty training set")
        print("train", split, len(hist), flush=True)
        models = {}
        for name, width in SIZES.items():
            models[name] = []
            for seed in SEEDS:
                models[name].append(train(hist, width, seed))
                print(name, seed, flush=True)
        with weights.open("xb") as f:
            torch.save({"version": "102", "nets": models}, f)
    print("test", n - split, len(test))
    for name, nets in load(weights).items():
        p, y = predict(nets, test[:, 8:])
        print(
            name,
            "Brier",
            float((p.mean(0) - test[:, 6]).square().mean()),
            "loss MSE",
            float((y.mean(0) - test[:, 7]).square().mean()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("quiet", "contacts", "weights"):
        p.add_argument(arg, type=Path)
    p.add_argument("--split", type=int, default=7264)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
