"""Train a conditional mixture on masked observations and post-game labels."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy

from junqi.models.arsenal import Arsenal, partition, probability
from junqi.models.formation import restore_into
from junqi.models.pursuit import network
from scripts.fit_pursuit import load


def data(folder, split, model):
    x, ranks, queries, y = load(folder, split)
    prior = torch.cat([model(batch) for batch in x.split(512)])
    return x, prior, ranks, queries, y.double()


def losses(model, x, prior, ranks, queries, y):
    gate, weights = model(x, prior)
    normal = partition(weights)
    p = probability(gate, weights, queries, normal)
    idx = ranks[:, None, :, None].expand(-1, gate.size(1), -1, -1)
    picked = weights.gather(-1, idx).squeeze(-1)
    loglik = gate.log() + picked.log().sum(-1) - normal.log()
    nll = -loglik.logsumexp(-1).mean() / ranks.size(1)
    loss = nll + binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), y)
    return loss, (p - y).square().sum(), p.sum()


@torch.no_grad()
def validate(model, valid):
    rows = [
        losses(model, *batch)
        for batch in zip(*(x.split(1024) for x in valid), strict=True)
    ]
    _, err, total = torch.stack([torch.stack(row) for row in rows]).sum(0).tolist()
    return err / len(valid[0]), total


def fit(folder, prior, out, epochs, warm):
    if out.exists() or epochs < 1:
        raise ValueError("use a new path and positive epoch count")
    torch.set_num_threads(1)
    torch.manual_seed(600123)
    base = restore_into(
        network(), torch.load(prior, weights_only=True, map_location="cpu")
    )
    train, valid = [data(folder, split, base) for split in ("train", "valid")]
    model = Arsenal()
    if warm is not None:
        model.load_state_dict(torch.load(warm, weights_only=True, map_location="cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001 if warm else 0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    best = float("inf")
    print(
        "train/valid",
        len(train[0]),
        len(valid[0]),
        "before",
        validate(model, valid),
        flush=True,
    )
    for epoch in range(epochs):
        for ids in torch.randperm(len(train[0])).split(512 if warm else 1024):
            loss, *_ = losses(model, *(a[ids] for a in train))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2, error_if_nonfinite=True
            )
            opt.step()
        schedule.step()
        error, total = validate(model, valid)
        if error < best:
            torch.save(model.state_dict(), out)
            best = error
        print(epoch + 1, error, total, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "prior", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--warm", type=Path)
    fit(**vars(p.parse_args()))
