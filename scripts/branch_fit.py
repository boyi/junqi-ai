"""Fit direct and conditional returns. Select epochs on unmodified development games."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.models.branch_value import MODES, Outcomes, Values
from scripts.branch_pairs import POOLS


def read(folder, split):
    rows = []
    with (folder / f"{split}.jsonl").open() as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r["game"] != i or (
                "x" in r and r["y"][1 if r["direct"] else 2] != r["base"]
            ):
                raise ValueError("misaligned control")
            rows.append(r)
    if len(rows) != 2 * POOLS[split][1]:
        raise ValueError("incomplete split")
    return rows


def batch(rows, swaps=False):
    items = [
        (r["x"], r[k])
        for r in rows
        for k in (("y", "extra") if swaps else ("y",))
        if k in r
    ]
    x = torch.tensor([a for a, _ in items], dtype=torch.float32)
    y = torch.tensor([b for _, b in items], dtype=torch.float32)
    if ((x[:, 58] == 1) & (y[:, 0] == 2)).any():
        raise ValueError("impossible recapture")
    return x, y


def loss(pred, y, mode):
    label = y[:, 0].long()
    if mode == "outcomes":
        return F.cross_entropy(pred, label)
    z = pred[:, 0] if mode == "direct" else pred[torch.arange(len(y)), label]
    err = z - y[:, 1:]
    return err.square().mean() + 2 * (err[:, 0] - err[:, 1]).square().mean()


def train(mode, data, dev):
    torch.manual_seed(145)
    x, y = data
    model = Outcomes() if mode == "outcomes" else Values(mode != "direct")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = float("inf")
    for epoch in range(1, 41):
        for ids in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss(model(x[ids]), y[ids], mode).backward()
            opt.step()
        with torch.no_grad():
            error = loss(model(dev[0]), dev[1], mode).item()
            if error < best:
                chosen, best, step = deepcopy(model), error, epoch
    print(mode, len(x), step, best, flush=True)
    return chosen.eval()


def run(folder, output):
    torch.set_num_threads(1)
    rows = read(folder, "train")
    dev = batch(read(folder, "dev"))
    for mode in ("outcomes", *MODES):
        net = train(mode, batch(rows, mode == "paired"), dev)
        with (output / f"{mode}.pt").open("xb") as f:
            torch.save(net.state_dict(), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
