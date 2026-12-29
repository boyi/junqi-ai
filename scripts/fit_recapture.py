"""Fit a residual log-odds model using only decisions with two nonempty groups."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits as nll

from junqi.models.recapture import Recapture
from scripts.pursuit_pairs import load
from scripts.recapture_pairs import build


def tensors(rows):
    pairs = [r for r in rows if r["x"] is not None]
    return (
        torch.tensor([r["x"] for r in pairs], dtype=torch.float32),
        torch.tensor([r["take"] for r in pairs], dtype=torch.float32),
    )


def fit(train, valid, *, epochs=100):
    x, y = train
    a, b = valid
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(67103)
        model = Recapture()
    order = torch.Generator().manual_seed(67104)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
    best = float("inf")
    chosen = None
    for epoch in range(epochs + 1):
        if epoch:
            for idx in torch.randperm(len(x), generator=order).split(128):
                opt.zero_grad()
                loss = nll(model(x[idx]), y[idx])
                loss.backward()
                opt.step()
        with torch.no_grad():
            error = nll(model(a), b).item()
            if error < best:
                best = error
                chosen = epoch, {k: v.clone() for k, v in model.state_dict().items()}
    if chosen is None:
        raise ValueError("no finite validation loss")
    return chosen


@torch.no_grad()
def report(state, rows):
    model = Recapture()
    model.load_state_dict(state)
    x, y = tensors(rows)
    for name, scores in (("prior", x[:, 0]), ("learned", model(x))):
        p = scores.sigmoid()
        print(
            name,
            len(y),
            "nll",
            nll(scores, y).item(),
            "brier",
            (p - y).square().mean().item(),
            "correct",
            int(((p > 0.5) == y.bool()).sum()),
        )


def run(original, folder, out):
    torch.set_num_threads(1)
    train, valid = (load(folder / (s + ".pt")) for s in ("train", "valid"))
    tune = [r for r in valid if r["key"] % 2 == 0]
    epoch, weights = fit(tensors(train), tensors(tune))
    print("epoch", epoch)
    for name, rows in [
        ("train", train),
        ("selection", tune),
        ("held", [r for r in valid if r["key"] % 2 == 1]),
    ]:
        print(name)
        report(weights, rows)
    out.mkdir()
    for mode, tag in [
        ("prior", "067P"),
        ("majority", "067H"),
        ("average", "067"),
        ("robust", "067R"),
    ]:
        build(original, out / (tag + ".pt"), mode, weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("original", "folder", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
