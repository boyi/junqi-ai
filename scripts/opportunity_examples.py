"""Sample only from observable prefixes; attach original ranks afterwards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.opportunity import features
from junqi.search.evidence import ORIGINS, Evidence
from junqi.training.storage import records
from scripts.posterior_examples import chunks


def positions(game):
    mem = [Memory(private_setup(game["initial"], p), p, game["first"]) for p in (0, 1)]
    used = {}
    for t, event in enumerate(game["events"]):
        side = event[0]
        v = mem[side].decision()
        n = len({i for i, j in v.actions})
        key = (side, n)
        count, last = used.get(key, (0, -12))
        if n <= 2 and len(v.actions) >= 2 and count < 3 and t - last >= 12:
            used[key] = (count + 1, t)
            yield t, side, v
        for m in mem:
            m.push(event)


def examples(game):
    replay(game)
    for t, p, v in positions(game):
        x = features(v, Evidence(v.history))
        initial = game["initial"]
        truth = [(initial[59 - i] if p else -initial[i]) - 1 for i in ORIGINS]
        if any(not a[y] for a, y in zip(x, truth, strict=True)):
            raise ValueError("impossible rank")
        yield x, truth, (game["game"], t, p)


def batch(games):
    rows = [r for game in games for r in examples(game)]
    if rows:
        x, y, index = zip(*rows)
        return np.array(x, np.float32), np.array(y, np.int64), np.array(index, np.int64)


def collect(source, out, workers):
    out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for label in ("valid", "train"):
            games = records(source / (label + ".jsonl"))
            allowed = range(8) if label == "train" else {8}
            results = []
            for i, part in enumerate(pool.map(batch, chunks(games, allowed)), 1):
                if part:
                    results.append(part)
                if i % 32 == 0:
                    print(label, i, flush=True)
            data = {
                k: torch.from_numpy(np.concatenate(items))
                for k, items in zip(("x", "y", "index"), zip(*results), strict=True)
            }
            print(label, data["x"].shape, flush=True)
            torch.save(data, out / (label + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    collect(**vars(parser.parse_args()))
