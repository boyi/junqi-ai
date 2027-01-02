"""Fit on whole 163-180 cohorts; select epochs only by 181 cross-entropy."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.battle202 import WIDTH, Forecast, load
from scripts.fit200 import FILES


def data(source, indices):
    a = torch.from_numpy(
        np.concatenate(
            [np.load(source / f"{n}.npy", allow_pickle=False) for n in indices]
        )
    )
    if (
        a.ndim != 2
        or a.size(1) != WIDTH + 2
        or not len(a)
        or not torch.isfinite(a).all()
        or not torch.allclose(a[:, 2:6].sum(1), torch.ones(len(a)))
        or not ((a[:, 0] >= 0) & (a[:, 0] <= 3) & (a[:, 0] == a[:, 0].floor())).all()
    ):
        raise ValueError("invalid dataset")
    target = a[:, 0].long()
    if not (a[torch.arange(len(a)), target + 2] > 0).all():
        raise ValueError("incompatible label")
    print(
        "rows",
        len(a),
        "played",
        int(a[:, 1].sum()),
        "labels",
        target.bincount().tolist(),
    )
    return a[:, 2:].contiguous(), target


@torch.no_grad()
def nll(net, x, y):
    return F.cross_entropy(net(x), y).item()


def train(source):
    torch.manual_seed(20201)
    torch.set_num_threads(1)
    valid = len(FILES) - 1
    if FILES[valid] != "181/base":
        raise ValueError("changed holdout")
    x, y = data(source, range(valid))
    dev = data(source, [valid])
    net = Forecast()
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = (nll(net, *dev), 0, copy.deepcopy(net))
    print("baseline", best[0])
    for epoch in range(1, 17):
        for batch in torch.randperm(len(y)).split(2048):
            loss = F.cross_entropy(net(x[batch]), y[batch])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        value = nll(net, *dev)
        if not np.isfinite(value):
            raise ValueError("bad validation loss")
        print(epoch, value, flush=True)
        if value < best[0]:
            best = value, epoch, copy.deepcopy(net)
    print("selected", best[:2])
    values = {name: t.tolist() for name, t in best[2].state_dict().items()}
    if nll(load(values), *dev) != best[0]:
        raise ValueError("different restored predictions")
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    weights = train(a.source)
    with a.output.open("x") as out:
        json.dump(weights, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
