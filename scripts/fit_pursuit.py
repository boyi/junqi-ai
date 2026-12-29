"""Train masked rank marginals with or without a shared plan-level loss."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy

from junqi.models.pursuit import estimate, network


def load(directory, split):
    d = torch.load(directory / (split + ".pt"), map_location="cpu", weights_only=True)
    return d["x"], d["ranks"].long(), d["mask"].float(), d["win"].float()


def losses(model, x, ranks, mask, y):
    z = model(x)
    nll = -z.gather(-1, ranks[..., None]).squeeze(-1).clamp_min(1e-10).log()
    live = x[:, :, 12]
    p = estimate(z, mask)
    bce = binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y)
    return (
        (nll * (0.2 + live)).mean(),
        bce,
        (nll * live).sum(),
        live.sum(),
        ((p - y) ** 2).sum(),
        p.sum(),
    )


@torch.no_grad()
def validate(model, data):
    model.eval()
    chunks = list(zip(*(x.split(512) for x in data), strict=True))
    a = torch.stack([torch.stack(losses(model, *batch)) for batch in chunks])
    nll, n, error, total = a[:, 2:].sum(0).tolist()
    return nll / n, error / len(data[0]), total


def fit(data, out, epochs, rank_only):
    if out.exists():
        raise ValueError("choose a new output path")
    torch.set_num_threads(1)
    torch.manual_seed(590123)
    valid = load(data, "valid")
    train = load(data, "train")
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0005)
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(train[0])).split(512):
            rank, plan, *_ = losses(model, *(a[ids] for a in train))
            opt.zero_grad()
            (rank if rank_only else rank + plan).backward()
            opt.step()
        schedule.step()
        nll, error, total = validate(model, valid)
        if error < best:
            torch.save(model.state_dict(), out)
            best = error
        print(epoch + 1, nll, error, total, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--rank-only", action="store_true")
    fit(**vars(p.parse_args()))
