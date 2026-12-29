"""Generate independent both-side search records, reserving bucket nine for tests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.training.storage import append
from scripts.posterior_games import mixed_half
from scripts.search_arena import play
from scripts.teach_probe import best


def setup(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)


def choose(role, view):
    return best(view, probabilities(actor, view))


def sample(job):
    i, validation, seed = job
    rng = Random(seed + i)
    a, b = (mixed_half(rng, validation) for _ in range(2))
    board = [-r for r in reversed(b)] + a
    return play(i + 1, board, rng.randrange(2), ("control", "control"), choose)


def run(path, out, workers, train, valid, seed):
    if min(workers, train, valid) < 1:
        raise ValueError("positive counts required")
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(path,)) as pool:
        jobs = [(i, i < valid, seed) for i in range(valid + train)]
        for i, row in enumerate(pool.map(sample, jobs)):
            b = row["initial"]
            key = min(tuple(b), tuple(-x for x in b[::-1]))
            if key in seen:
                raise ValueError("duplicate initial board")
            seen.add(key)
            append(out / ("valid.jsonl" if i < valid else "train.jsonl"), [row])
            if (i + 1) % 16 == 0:
                print(i + 1, len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--seed", type=int, default=603000)
    p.add_argument("--train", type=int, default=256)
    p.add_argument("--valid", type=int, default=128)
    run(**vars(p.parse_args()))
