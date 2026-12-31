"""Fit a conditional choice model using the opponent's own training formations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.inaction import SIDE, SITES, WIDTH, Choice, decisions, logits
from junqi.search.joint import LAYOUTS, MINES, NEAR
from junqi.training.storage import records
from scripts.formation_examples import label
from scripts.posterior_examples import chunks


def batch(games):
    data, chosen, labels, counts = [], [], [], np.zeros(len(LAYOUTS), dtype=np.int64)
    for game in games:
        replay(game)
        b = game["initial"]
        for side in (0, 1):
            mem = Memory(private_setup(b, side), side, game["first"])
            for event in game["events"]:
                mem.push(event)
            rows = list(decisions(mem.history))
            actual = label(b, side)
            counts[actual] += 1
            for x, y in rows:
                data.append(x)
                chosen.append(y)
                labels.append(actual)
    return (
        np.asarray(data, dtype=np.float32).reshape(-1, SIDE, WIDTH),
        np.asarray(chosen, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
        counts,
    )


def collect(paths, workers):
    games = chain.from_iterable(records(p) for p in paths)
    parts = []
    with ProcessPoolExecutor(workers) as pool:
        for i, piece in enumerate(pool.map(batch, chunks(games, range(8))), 1):
            parts.append(piece)
            if i % 64 == 0:
                print("batches", i, flush=True)
    if not parts:
        raise ValueError("empty training set")
    xs, ys, labels, counts = zip(*parts, strict=True)
    x, y, k = (torch.from_numpy(np.concatenate(z)) for z in (xs, ys, labels))
    available = MINES[:, SITES][k] == 0
    keep = ((x[:, :, 0] > 0) & available).any(1)
    if ((~keep) & (y != SIDE)).any():
        raise ValueError("incompatible origin label")
    return x[keep], y[keep], available[keep], torch.from_numpy(np.sum(counts, axis=0))


def fit(data, epochs, seed):
    x, y, available, counts = data
    torch.manual_seed(seed)
    net = Choice()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    if not len(y) or epochs < 1:
        raise ValueError("no training updates")
    print(
        "eligible",
        len(y),
        "used",
        int((y != SIDE).sum()),
        "openings",
        [int(counts[NEAR == i].sum()) for i in range(4)],
        flush=True,
    )
    for epoch in range(epochs):
        total = 0.0
        for ids in torch.randperm(len(y)).split(4096):
            loss = F.cross_entropy(logits(net, x[ids], available[ids]), y[ids])
            if not torch.isfinite(loss):
                raise ArithmeticError("invalid training loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        print(epoch + 1, round(total / len(y), 6), flush=True)
    return {
        "choice": net.state_dict(),
        "counts": counts,
        "epochs": epochs,
        "seed": seed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=119)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = collect(args.paths, args.workers)
    state = fit(data, args.epochs, args.seed)
    with args.output.open("xb") as out:
        torch.save(state, out)
