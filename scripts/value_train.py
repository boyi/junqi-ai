"""Train from terminal rewards, then compare counterfactual returns in pairs."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.search.rail_value import Net, Policy, mirror


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def model(path=None):
    torch.manual_seed(137)
    net = Net()
    if path:
        net.load_state_dict(load(path))
    return net


def policy(path, commitment=True):
    return Policy(model(path).eval(), commitment)


def loss(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    base = (bce[..., 0] + 0.25 * bce[..., 1:].sum(-1)).mean()
    if logits.shape[1] == 1:
        return base
    d = logits[..., 0].sigmoid().diff(dim=1)
    return base + 1.5 * F.mse_loss(d, y[..., 0].diff(dim=1))


def epoch(net, optimizer, examples, rng):
    x, a, y = examples
    n, width, _ = a.shape
    net.train()
    total = 0
    for ids in torch.randperm(n, generator=rng).split(256 // width):
        u, b = x[ids], a[ids]
        flip = torch.rand(len(ids), generator=rng) < 0.5
        u[flip], b[flip] = mirror(u[flip], b[flip])
        logits = net(u.repeat_interleave(width, dim=0), b.flatten(0, 1))
        z = loss(logits.reshape(-1, width, 3), y[ids])
        optimizer.zero_grad(set_to_none=True)
        z.backward()
        optimizer.step()
        total += z.item() * len(ids)
    return total / n


def run(source, output, paired, init):
    torch.set_num_threads(1)
    if init and not paired:
        raise ValueError("only paired fine tuning accepts an initial model")
    net = model(init)
    samples = load(source)
    if samples[1].shape[1] != (2 if paired else 1):
        raise ValueError("unexpected batch")
    rng = torch.Generator().manual_seed(1137 if paired else 137)
    # Same mini-batches, reflections and learning rates with and without pretraining.
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001 if paired else 0.003)
    for i in range(12 if paired else 4):
        print(i + 1, epoch(net, optimizer, samples, rng), flush=True)
    with output.open("xb") as f:
        torch.save(net.state_dict(), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--paired", action="store_true")
    p.add_argument("--init", type=Path)
    run(**vars(p.parse_args()))
