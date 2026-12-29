"""Train with identical seeds, splits and optimizer, with or without declined offers."""

import argparse
from pathlib import Path

import torch

from junqi.models.opportunity import RankNet, mask_inputs


def losses(model, x, y):
    pred = model(x)
    nll = -pred.gather(-1, y[..., None]).squeeze(-1).clamp_min(1e-12).log()
    live = x[:, :, 12]
    return (
        (nll * (0.2 + live)).mean(),
        (nll * live).sum(),
        live.sum(),
        ((pred.argmax(-1) == y) * live).sum(),
    )


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    batches = [
        losses(model, a, b) for a, b in zip(x.split(512), y.split(512), strict=True)
    ]
    _, nll, n, hits = torch.stack([torch.stack(row) for row in batches]).sum(0).tolist()
    return nll / n, hits / n


def fit(data, out, ablate, epochs, omit_captures=False):
    torch.set_num_threads(1)
    torch.manual_seed(580134)

    def load(label):
        d = torch.load(data / (label + ".pt"), map_location="cpu", weights_only=True)
        mask_inputs(d["x"], ablate=ablate, omit_captures=omit_captures)
        return d["x"], d["y"]

    x, y = load("train")
    valid = load("valid")
    model = RankNet()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0005)
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(x)).split(256):
            loss, *_ = losses(model, x[ids], y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        scheduler.step()
        error, accuracy = evaluate(model, *valid)
        if error < best:
            best = error
            torch.save(model.state_dict(), out)
        print(epoch + 1, error, accuracy, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ablate", action="store_true")
    group.add_argument("--omit-captures", action="store_true")
    p.add_argument("--epochs", type=int, default=20)
    fit(**vars(p.parse_args()))
