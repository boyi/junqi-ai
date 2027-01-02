"""Use matched starts and identical minibatches. No evaluation data during training."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from junqi.models.clock207 import SEEDS, Network, predict, read

EPOCHS = 12


def fit(a, seed, weight):
    torch.manual_seed(seed)
    x = a[:, 4:]
    target = a[:, 2:4].long()
    net = Network()
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp(min=0.15))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00025)
    for _ in range(EPOCHS):
        for ids in torch.randperm(len(a)).split(1024):
            logits = net(x[ids])
            loss = F.cross_entropy(
                logits[:, :3], target[ids, 0]
            ) + weight * F.cross_entropy(logits[:, 3:], target[ids, 1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    return net.state_dict()


def metrics(index, distribution):
    t = F.one_hot(index, num_classes=distribution.size(-1)).float()
    ce = F.nll_loss(distribution.clamp_min(1e-12).log(), index)
    brier = (t - distribution).square().sum(-1).mean()
    print(
        len(t),
        "CE",
        round(float(ce), 6),
        "Brier",
        round(float(brier), 6),
        "counts",
        t.sum(0).int().tolist(),
        "expected",
        distribution.sum(0).round().int().tolist(),
    )


def evaluate(a, path):
    end, soon = predict(read(path), a[:, 4:])
    print(path.name)
    metrics(a[:, 2].long(), end.mean(0))
    if path.stem == "joint":
        metrics(a[:, 3].long(), soon.mean(0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("fit", "score"))
    p.add_argument("data", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    items = torch.from_numpy(np.load(args.data, allow_pickle=False))
    if args.mode == "fit":
        args.directory.mkdir()
    for name, w in (("score", 0.0), ("joint", 0.7)):
        path = args.directory / (name + ".pt")
        if args.mode == "fit":
            states = []
            for seed in SEEDS:
                states.append(fit(items, seed, w))
                print(name, seed, flush=True)
            torch.save(states, path)
        else:
            evaluate(items, path)
