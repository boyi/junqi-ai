"""Build targets only after freezing each feature vector on the pre-move state."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np
import torch
from junqi._engine import Game

from junqi.models.leaf import features
from junqi.training.storage import records, save
from scripts.posterior_examples import chunks


def losses(board, event):
    """Senior, engineer and commander lost on this ply, for each side."""
    p, i, j, result = event[:4]
    y = np.zeros((2, 3), np.uint8)
    for side, rank, lost in (
        (p, abs(board[i]), result in (2, 3)),
        (1 - p, abs(board[j]), result in (1, 3)),
    ):
        if lost:
            y[side] = (7 <= rank <= 9, rank == 1, rank == 9)
    return y


def sample(rows):
    inputs, boards, labels, future = [], [], [], []
    for r in rows:
        game = Game(r["initial"], r["first"])
        events = r["events"]
        n = len(events)
        picked = sorted(Random(57081 + r["game"]).sample(range(n), min(12, n)))
        damage = []
        for t, event in enumerate(events):
            board, turn, quiet = game.get_global_state()
            if t in picked:
                inputs.append(features(board, turn, quiet, events[:t]))
                boards.append([*board, 1 - 2 * turn])
            damage.append(losses(board, event))
            if game.step(tuple(event[1:3])) != list(event):
                raise ValueError("invalid trajectory")
        if list(game.result() or ()) != list(r["result"]):
            raise ValueError("terminal mismatch")
        labels.extend([(game.get_rewards()[0] + 1) / 2] * len(picked))
        for t in picked:
            future.append(np.maximum.reduce(damage[t : t + 4]))
    return (
        np.asarray(inputs, np.int16),
        np.asarray(boards, np.int8),
        np.asarray(labels, np.float32),
        np.asarray(future, np.uint8),
    )


def collect(source, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for name, allowed in (("valid", [8]), ("train", range(8))):
            jobs = chunks(records(source / f"{name}.jsonl"), allowed)
            rows = []
            for n, row in enumerate(pool.map(sample, jobs), 1):
                rows.append(row)
                if n % 128 == 0:
                    print(name, n * 64, flush=True)
            data = [
                torch.from_numpy(np.concatenate(a)) for a in zip(*rows, strict=True)
            ]
            print(name, len(data[0]), flush=True)
            save(output / f"{name}.pt", data)
            del rows, data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    collect(args.source, args.output, args.workers)
