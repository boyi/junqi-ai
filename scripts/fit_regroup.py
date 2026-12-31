"""Regress on paired on-policy terminal point differences, selecting on dev only."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from junqi.envs.game import bucket
from junqi.formation_pool import SPLITS
from junqi.models.regroup import OPENING, WIDTH, Comparison, restore
from scripts.crossed_pairs import identity


def read(path, split, seen):
    xs, ys = [], []
    count = 0
    with path.open() as f:
        for r in map(json.loads, f):
            board = r["board"]
            for half in (board[30:], [-x for x in board[:30][::-1]]):
                key = identity(half)
                if key in seen or bucket(half) not in SPLITS[split]:
                    raise ValueError("wrong split or duplicate half")
                seen.add(key)
            count += 1
            used = set()
            for d in r["cases"]:
                first = d["first"]
                if (
                    first not in (0, 1)
                    or first in used
                    or d["t"] % 2 != first
                    or not 2 <= d["t"] < OPENING
                    or len(d["x"]) != 2
                    or any(len(x) != WIDTH for x in d["x"])
                    or len(d["scores"]) != 2
                    or any(s not in (0, 0.5, 1) for s in d["scores"])
                ):
                    raise ValueError("invalid comparison")
                used.add(first)
                xs.append(d["x"])
                ys.append(d["scores"])
    x = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.float32)
    if not xs or not x.isfinite().all():
        raise ValueError("invalid features")
    print(split, count, len(xs), int((y[:, 0] != y[:, 1]).sum()), flush=True)
    return x, y


@torch.no_grad()
def report(net, data):
    x, y = data
    diff = y[:, 1] - y[:, 0]
    est = net(x)
    keep = est > 0
    print("control", float(y[:, 0].sum()), "always", float(y[:, 1].sum()))
    print(
        "learned",
        int(keep.sum()),
        float(torch.where(keep, y[:, 1], y[:, 0]).sum()),
        int((diff[keep] > 0).sum()),
        int((diff[keep] < 0).sum()),
    )
    print("mse", float(diff.square().mean()), float((est - diff).square().mean()))


def train(train, dev, output, epochs):
    if epochs < 1:
        raise ValueError("invalid epochs")
    torch.set_num_threads(1)
    torch.manual_seed(12503)
    seen = set()
    x, y = read(train, "train", seen)
    v, w = read(dev, "dev", seen)
    reward = y[:, 1] - y[:, 0]
    net = Comparison()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = None
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(x)).split(192):
            loss = (net(x[ids]) - reward[ids]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
        with torch.no_grad():
            err = float((net(v) - (w[:, 1] - w[:, 0])).square().mean())
        print(epoch, err, flush=True)
        if best is None or err < best[0]:
            best = err, epoch, deepcopy(net.state_dict())
    print("selected", best[:2])
    state = {k: t.double().round(decimals=7).tolist() for k, t in best[2].items()}
    report(restore(state), (v, w))
    with output.open("x") as f:
        print(json.dumps(state, separators=(",", ":")), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=30)
    train(**vars(p.parse_args()))
