"""Train a value on complete self-play games, holding out whole formations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from random import Random

import numpy as np
import torch
from junqi._engine import Game
from torch.nn.functional import binary_cross_entropy_with_logits

from junqi.models.outcome import Outcome, features, restore
from junqi.models.policy import load_actor
from junqi.training.storage import records, save
from scripts.posterior_examples import chunks


def sample(rows):
    inputs, positions, labels = [], [], []
    for r in rows:
        game = Game(r["initial"], r["first"])
        n = len(r["events"])
        steps = set(Random(57081 + r["game"]).sample(range(n), min(12, n)))
        for t, event in enumerate(r["events"]):
            if t in steps:
                board, turn, quiet = game.get_global_state()
                inputs.append(features(board, turn, quiet))
                positions.append([*board, 1 - 2 * turn])
            if game.step(tuple(event[1:3])) != list(event):
                raise ValueError("invalid trajectory")
        if list(game.result() or ()) != list(r["result"]):
            raise ValueError("terminal mismatch")
        labels.extend([(game.get_rewards()[0] + 1) / 2] * len(steps))
    return (
        np.asarray(inputs, np.int16),
        np.asarray(positions, np.int8),
        np.asarray(labels, np.float32),
    )


def collect(pool, source, allowed):
    jobs = chunks(records(source), allowed)

    def batches():
        while pack := list(islice(jobs, 4)):
            yield [row for batch in pack for row in batch]

    rows = []
    for k, r in enumerate(pool.map(sample, batches()), 1):
        rows.append(r)
        if k % 32 == 0:
            print(source.stem, k * 256, flush=True)
    return [
        torch.from_numpy(np.concatenate(parts)) for parts in zip(*rows, strict=True)
    ]


@torch.no_grad()
def metrics(pred, y):
    return {
        "brier": (pred.sigmoid() - y).square().mean().item(),
        "loss": binary_cross_entropy_with_logits(pred, y).item(),
    }


def train(x, y, v, z, epochs):
    net = Outcome()
    net.mean.copy_(x.mean((0, 1)))
    net.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(0.25))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for i in torch.randperm(len(y)).split(2048):
            opt.zero_grad()
            loss = binary_cross_entropy_with_logits(net(x[i]), y[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        with torch.no_grad():
            score = metrics(torch.cat([net(p) for p in v.split(4096)]), z)
        print(json.dumps({"epoch": epoch, **score}), flush=True)
        if score["brier"] < best:
            best = score["brier"]
            chosen = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return restore(chosen)


def run(data, base, out, workers, epochs):
    if epochs <= 0 or out.exists():
        raise ValueError("expected positive epochs and a fresh output")
    torch.set_num_threads(1)
    with ProcessPoolExecutor(workers) as pool:
        x, _, y = collect(pool, data / "train.jsonl", range(8))
        v, p, z = collect(pool, data / "valid.jsonl", [8])
    before = load_actor(base).search.value
    with torch.no_grad():
        original = metrics(torch.cat([before(r.long()) for r in p.split(4096)]), z)
    print(
        json.dumps({"train": len(y), "validation": len(z), "base": original}),
        flush=True,
    )
    torch.manual_seed(57081)
    result = train(x.float(), y, v.float(), z, epochs)
    save(out, result.state_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    run(**vars(p.parse_args()))
