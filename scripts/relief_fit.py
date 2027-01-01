"""Fit paired terminal returns. The development split selects each stopping time."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.models import relief as model
from scripts.relief_pairs import POOLS


def read(folder, split):
    with (folder / f"{split}-feat.jsonl").open() as f:
        rows = list(map(json.loads, f))
    if split in POOLS and (
        len(rows) != 2 * POOLS[split][1]
        or any(row["group"] != split or row["game"] != i for i, row in enumerate(rows))
    ):
        raise ValueError("wrong games for split")
    return rows


def batch(rows):
    pairs = [row for row in rows if "x" in row]
    x = torch.tensor([r["x"] for r in pairs], dtype=torch.float32)
    y = torch.tensor([[r["base"], r["score"]] for r in pairs], dtype=torch.float32)
    event = torch.tensor([r["event"] for r in pairs], dtype=torch.long)
    if (
        x.shape != (len(pairs), model.WIDTH)
        or not torch.isfinite(x).all()
        or not torch.allclose(x[:, -4:].sum(1), torch.ones(len(x)), atol=1e-5)
        or (x[torch.arange(len(x)), event - 4] <= 0).any()
        or not ((event >= 0) & (event < 4)).all()
    ):
        raise ValueError("invalid example")
    return x, y, event


def paired(prediction, y):
    err = prediction - y
    return err.square().mean() + 2 * err.diff(dim=1).square().mean()


def objective(net, x, y, event):
    mean, conditional, logp = net(x)
    main = paired(mean, y)
    if logp is None:
        return main
    oracle = conditional[torch.arange(len(x)), event]
    return main + paired(oracle, y) + 0.12 * F.cross_entropy(logp, event)


def train(mode, data, dev):
    torch.manual_seed(148)
    net = model.Returns(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = float("inf")
    rng = torch.Generator().manual_seed(14801)
    for step in range(1, 41):
        net.train()
        for ids in torch.randperm(len(data[0]), generator=rng).split(192):
            opt.zero_grad()
            loss = objective(net, *(x[ids] for x in data))
            if not torch.isfinite(loss):
                raise ValueError("invalid objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
        with torch.no_grad():
            x, y, _ = dev
            # Validate the actual public decision without conditioning on its label.
            val = float(paired(net.eval()(x)[0], y))
            if val < best:
                best, epoch, state = val, step, deepcopy(net.state_dict())
    print(mode, len(data[0]), len(dev[0]), epoch, best, flush=True)
    return state


def run(folder):
    torch.set_num_threads(1)
    data, dev = [batch(read(folder, s)) for s in ("train", "dev")]
    for mode in model.MODES:
        weights = train(mode, data, dev)
        with (folder / f"relief-{mode}.pt").open("xb") as f:
            torch.save(weights, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(**vars(p.parse_args()))
