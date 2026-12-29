"""Fit horizon weights on the return difference of two 061 continuations."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.models.bounds import Mixture, evidence
from junqi.models.policy import load_actor
from junqi.search.commitment import MIN_GAIN
from scripts.bounds_data import check_parent
from scripts.bounds_pairs import build
from scripts.fit_entry_contrast import data


def fit(parent, train, valid, *, epochs=200):
    with torch.no_grad():
        inputs = evidence(parent, train[0])
        held = evidence(parent, valid[0])
    model = Mixture()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.04, weight_decay=0.05)
    chosen = None
    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch:
            optimizer.zero_grad()
            error = F.mse_loss(model(*inputs), train[1])
            penalty = sum(t.square().sum() for t in model.parameters())
            (error + 0.0001 * penalty).backward()
            optimizer.step()
        with torch.no_grad():
            loss = F.mse_loss(model(*held), valid[1]).item()
            if loss < best:
                best = loss
                chosen = epoch, {k: v.clone() for k, v in model.state_dict().items()}
    if chosen is None:
        raise ValueError("non-finite validation loss")
    return chosen


@torch.no_grad()
def summary(model, sample):
    x, y, _ = sample
    score, _ = model(x)
    switch = score > MIN_GAIN
    gains = y[switch]
    return {
        "n": len(y),
        "mse": F.mse_loss(score, y).item(),
        "changed": int(switch.sum()),
        "points": gains.sum().item(),
        "better": int((gains > 0).sum()),
        "worse": int((gains < 0).sum()),
    }


def run(base, spatial, folder, out):
    torch.set_num_threads(1)
    check_parent(base, spatial)
    parent = load_actor(spatial).search.contrast
    train, valid = [data([folder], s, "full") for s in ("train", "valid")]
    epoch, state = fit(parent, train, valid)
    out.mkdir(exist_ok=False)
    weights = out / "mixture.pt"
    with weights.open("xb") as stream:
        torch.save(state, stream)
    print("selected", epoch)
    print("065S", summary(parent, valid))
    for mode, tag in (("plain", "066N"), ("limit", "066B"), ("mixture", "066")):
        dest = out / (tag + ".pt")
        build(spatial, dest, mode, weights if mode == "mixture" else None)
        model = load_actor(dest).search.contrast
        print(tag, summary(model, valid))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "spatial", "folder", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
