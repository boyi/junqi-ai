"""Fine-tune the outcome critic on paired terminal-score differences from 045."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.models.outcome import WIDTH, features, restore
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.horizon import rollouts
from junqi.training.storage import save
from scripts.distill_teacher import games, prefix


def observe(sims):
    # Preserve (first, second) adjacency. A terminal node has an exact score.
    x = np.zeros((len(sims), 2, WIDTH), dtype=np.int16)
    z = np.full(len(sims), -1.0, np.float32)
    for i, s in enumerate(sims):
        if s.game.is_terminal():
            z[i] = (1 + s.game.get_rewards()[0]) / 2
        else:
            x[i] = features(*s.game.get_global_state())
    return x, z


def init(base):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)
    if actor.search.replies is None:
        raise ValueError("045 replies required")


def extract(job):
    rec, row = job
    v, _ = prefix(rec, row)
    moves = tuple(map(tuple, row["actions"]))
    if len(set(moves)) != 2 or len(moves) != 2 or not set(moves) <= set(v.actions):
        raise ValueError("invalid action pair")
    ev = Evidence(v.history)
    pred = actor.search.distribution(ev, v.history).tolist()
    pair = rollouts(actor, v, ev, pred, moves, "outcome", observe)
    if not pair:
        return None
    x, z = zip(*pair, strict=True)
    return np.concatenate(x), np.concatenate(z), row["scores"]


def jobs(data, archive, key, seen):
    pairs = list(games(data / key / "games.jsonl", archive / f"both-{key}.jsonl"))
    if key == "c":
        pairs = pairs[: len(pairs) // 2]
    for _, r in pairs:
        if r["board"] in seen:
            raise ValueError("overlapping pairs")
        seen.add(r["board"])
    return pairs


def collect(pool, pairs):
    batch = [x for x in pool.map(extract, pairs, chunksize=16) if x is not None]
    return tuple(
        torch.from_numpy(np.stack(xs)).float() for xs in zip(*batch, strict=True)
    )


def objective(model, x, fixed, target):
    probs = model(x.flatten(0, 1)).sigmoid().reshape_as(fixed)
    p = torch.where(fixed < 0, probs, fixed).reshape(len(x), -1, 2).mean(1)
    error = p - target
    return (error[:, 1] - error[:, 0]).square().mean(), error.mean(1).square().mean()


def fit(net, train, valid, epochs):
    model = restore(net).requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007)

    def loss(batch, index):
        return objective(model, *(t[index] for t in batch))

    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch:
            for i in torch.randperm(len(train[0])).split(128):
                opt.zero_grad()
                diff, level = loss(train, i)
                (diff + 0.1 * level).backward()
                opt.step()
        with torch.no_grad():
            splits = torch.arange(len(valid[0])).split(128)
            mse = sum(loss(valid, i)[0].item() * len(i) for i in splits) / len(valid[0])
        if mse < best:
            best = mse
            chosen = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(json.dumps({"epoch": epoch, "mse": mse}), flush=True)
    return chosen


def run(base, initial, data, archive, out, workers, epochs):
    if out.exists() or epochs < 1:
        raise ValueError("expected positive epochs and a fresh file")
    torch.set_num_threads(1)
    seen = set()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base,)) as pool:
        valid = collect(pool, jobs(data, archive, "c", seen))
        print("validation", len(valid[0]), flush=True)
        train = collect(
            pool, jobs(data, archive, "a", seen) + jobs(data, archive, "b", seen)
        )
        print("train", len(train[0]), flush=True)
    torch.manual_seed(57406)
    net = torch.load(initial, map_location="cpu", weights_only=True)
    save(out, fit(net, train, valid, epochs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "initial", "data", "archive", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    run(**vars(p.parse_args()))
