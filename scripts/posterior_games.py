"""Sample complete self-play games with independently varied flag coverage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch
from junqi._engine import formation

from junqi.envs.game import LAYOUTS, arrange, bucket, replay
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append


def half(rng, validation):
    style = rng.choice((*LAYOUTS, "reserve", "screen", "reserve"))
    # Vary the number of mines guarding the flag independently of front-line
    # style. Leave the officer ranks in the two headquarters untouched.
    n = rng.randrange(4)
    allowed = [8] if validation else range(8)
    while True:
        army = formation(rng.getrandbits(64), 0)[30:]
        arrange(army, "fortress" if style == "random" else style, rng)
        flag = army.index(12)
        entrances = (flag - 5, flag - 1, flag + 1)
        spare = sorted(set(range(20, 30)) - set(entrances) - {26, 28})
        for i, j in zip(rng.sample(entrances, n), rng.sample(spare, n), strict=True):
            army[i], army[j] = army[j], army[i]
        if bucket(army) in allowed:
            return army


def init(model):
    global fast
    torch.set_num_threads(1)
    fast = load_actor(model)
    del fast.search


def batch(job):
    seed, valid, first_id, size = job
    rng = Random(seed)
    torch.manual_seed(seed)
    tables = []
    for i in range(size):
        a, b = half(rng, valid), half(rng, valid)
        board = [-r for r in reversed(b)] + a
        tables.append(Table(first_id + i, board, rng.randrange(2), ("fast", "fast")))
    play(tables, {"fast": fast}, rng, sample=bool(seed % 2))
    rows = [t.record() for t in tables]
    for rec in rows:
        replay(rec)
    return rows


def generate(model, out, workers, batches, validation, seed):
    if min(workers, batches, validation) < 1:
        raise ValueError("positive batch counts and worker count required")
    out.mkdir(parents=True, exist_ok=False)
    size = 64
    seen = set()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model,)) as pool:
        jobs = [
            (seed + i, i >= batches, size * i + 1, size)
            for i in range(batches + validation)
        ]
        for i, rows in enumerate(pool.map(batch, jobs)):
            for r in rows:
                b = r["initial"]
                key = min(tuple(b), tuple(-x for x in reversed(b)))
                if key in seen:
                    raise ValueError("repeated training board")
                seen.add(key)
            append(out / ("valid.jsonl" if i >= batches else "train.jsonl"), rows)
            if (i + 1) % 16 == 0 or i + 1 == len(jobs):
                print(i + 1, len(jobs), len(seen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batches", type=int, default=256)
    p.add_argument("--validation", type=int, default=64)
    p.add_argument("--seed", type=int, default=560400)
    generate(**vars(p.parse_args()))
