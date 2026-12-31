"""Distil 061's rank beliefs into an auxiliary task, with an identical control."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.feint import WIDTH
from junqi.models.feint_net import MODES, SEEDS, Response, load, predict


def data(path):
    with np.load(path, allow_pickle=False) as z:
        n = int(z["groups"])
        a = torch.from_numpy(z["rows"])
    if (
        not len(a)
        or a.ndim != 2
        or a.shape[1] != WIDTH + 11
        or not torch.isfinite(a).all()
    ):
        raise ValueError("invalid training table")
    g = a[:, 0]
    if not ((g == g.long()) & (g >= 0) & (g < n)).all():
        raise ValueError("invalid layout")
    y = a[:, 7:11]
    if (
        (y < 0).any()
        or (y[:, :2].sum(1) > 1.00001).any()
        or (y[:, 3] > y[:, 2]).any()
        or not ((y[:, 2:] == 0) | (y[:, 2:] == 1)).all()
    ):
        raise ValueError("invalid supervision")
    return n, a


def train(rows, mode, seed):
    torch.manual_seed(seed)
    net = Response()
    x = rows[:, 11:].contiguous()
    y = rows[:, 7:9]
    target = torch.cat((y, (1 - y.sum(1, keepdim=True)).clamp_min(0)), 1)
    answer = rows[:, 9:11].sum(1).long()
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.05))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(14):
        if epoch == 11:
            opt.param_groups[0]["lr"] = 0.0006
        for i in torch.randperm(len(x)).split(1024):
            belief, reply = net(x[i])
            loss = F.cross_entropy(reply, answer[i])
            if mode == "joint":
                loss = loss + F.cross_entropy(belief, target[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
    return net.state_dict()


def run(path, weights, split, check):
    torch.set_num_threads(1)
    n, a = data(path)
    if not (0 if check else 1) <= split < n:
        raise ValueError("invalid group split")
    hist, test = a[a[:, 0] < split], a[a[:, 0] >= split]
    if not len(test) or (not check and not len(hist)):
        raise ValueError("empty partition")
    if not check:
        if weights.exists():
            raise FileExistsError(weights)
        models = {}
        print("train", split, len(hist), flush=True)
        for mode in MODES:
            models[mode] = []
            for seed in SEEDS:
                print(mode, seed, flush=True)
                models[mode].append(train(hist, mode, seed))
        with weights.open("xb") as f:
            torch.save({"version": "103", "models": models}, f)
    print("test", n - split, len(test), "targets", test[:, 7:11].mean(0).tolist())
    for mode, nets in load(weights).items():
        out = predict(nets, test[:, 11:]).mean(0)
        # The plain model's three latent categories have no assigned rank labels.
        start = 0 if mode == "joint" else 2
        mse = (out - test[:, 7:11]).square().mean(0)
        print(mode, "MSE", mse[start:].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--split", type=int, default=7264)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
