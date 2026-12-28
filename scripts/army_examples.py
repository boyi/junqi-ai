"""Observe the same formation during play and after the final public event."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.army import CHANNELS, features, transcript
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.joint import LAYOUTS
from junqi.search.posterior import domains, layouts
from junqi.training.storage import records, save
from scripts.formation_examples import label, positions
from scripts.posterior_examples import chunks


def examples(game):
    replay(game)
    for side in (0, 1):
        own = private_setup(game["initial"], side)
        memory = Memory(own, side, game["first"])
        observations = [
            (features(v, ev), ids, targets)
            for _, v, ev, ids, targets in positions(memory, game["events"])
        ]
        end = transcript(own, side, game["first"], game["events"])
        ev = Evidence(end.history)
        observations.append((features(end, ev), layouts(domains(ev)), set()))
        # Only the referee attaches the training label, after freezing inputs.
        truth = label(game["initial"], side)
        for x, ids, targets in observations:
            if truth not in ids:
                raise ValueError("incompatible training label")
            yield x, ids, targets, truth


def batch(games):
    rows = [r for g in games for r in examples(g)]
    n = len(rows)
    x = np.empty((n, len(ORIGINS), CHANNELS), dtype=np.float32)
    mask = np.zeros((n, len(LAYOUTS)), dtype=bool)
    targets = np.zeros((n, 10), dtype=bool)
    labels = np.empty(n, dtype=np.int64)
    for i, (data, ids, cells, truth) in enumerate(rows):
        x[i] = data
        mask[i, list(ids)] = True
        targets[i, sorted(cells)] = True
        labels[i] = truth
    return x, mask, targets, labels


def collect(source, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for name, allowed in (("valid", [8]), ("train", range(8))):
            parts = []
            data = chunks(records(source / f"{name}.jsonl"), allowed)
            for n, part in enumerate(pool.map(batch, data), 1):
                parts.append(part)
                if n % 64 == 0:
                    print(name, n, flush=True)
            result = [
                torch.from_numpy(np.concatenate(x)) for x in zip(*parts, strict=True)
            ]
            save(output / f"{name}.pt", result)
            print(name, len(result[-1]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    collect(**vars(p.parse_args()))
