"""Fit a deployment mixture against fast policies with different opening memories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from random import Random

import numpy as np
import torch

from junqi.envs.game import replay
from junqi.formation_pool import ARMS, WEB, draw
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from scripts.crossed_pairs import identity
from scripts.layout_memory import Remember

READERS = ("plain", "web", "pool")


def stream(seed, name):
    return Random(f"121 {seed} {name}")


def sample(rng, arms, split, n, seen):
    rows = []
    for _ in range(n):
        half = draw(rng.choice(arms), split, rng)
        key = identity(half)
        if key in seen:
            raise ValueError("duplicate or reflected opening")
        seen.add(key)
        rows.append(half)
    return rows


def opponent(rng, split):
    return draw(rng.choice([*WEB, "advanced", "random"]), split, rng)


def fast(path, memories):
    plain = load_actor(path)
    del plain.search
    actors = {"plain": plain}
    for name, history in memories.items():
        if name in actors or not history:
            raise ValueError("invalid reader")
        actor = copy(plain)
        actor.search = Remember(history)
        actors[name] = actor
    return actors


def setup(path, memories):
    global players
    torch.set_num_threads(1)
    players = fast(path, memories)


def points(record):
    winner = record["result"][0]
    return 0.5 if winner == 2 else float(winner == 0)


def play_batch(boards, reader, flip=False):
    roles = ("plain", reader)
    tables = []
    for b in boards:
        for first in (0, 1):
            initial = [-x for x in b[::-1]] if flip else b.copy()
            tables.append(
                Table(
                    len(tables) + 1,
                    initial,
                    first ^ int(flip),
                    roles[::-1] if flip else roles,
                )
            )
    play(tables, players, Random(121))
    records = [t.record() for t in tables]
    for row in records:
        replay(row)
    return records


def train_batch(boards):
    result = []
    for name in READERS:
        result.append([points(r) for r in play_batch(boards, name)])
    return result


def scenarios(seed, count):
    seen = set()
    memories = {}
    for name, pool in (("web", WEB), ("pool", ARMS)):
        memories[name] = sample(stream(seed, name), pool, "train", 512, seen)
    rng = stream(seed, "opponent")
    opponents = [opponent(rng, "train") for _ in range(count)]
    for half in opponents:
        key = identity(half)
        if key in seen:
            raise ValueError("repeated opponent")
        seen.add(key)
    armies = [sample(stream(seed, arm), [arm], "train", count, seen) for arm in ARMS]
    return memories, opponents, armies


def train(base, output, count=256, workers=4, seed=12102):
    if count < 32 or count % 32:
        raise ValueError("use whole blocks of 32")
    memories, opponents, armies = scenarios(seed, count)

    def tasks():
        for row in armies:
            boards = [
                [-x for x in b[::-1]] + a for a, b in zip(row, opponents, strict=True)
            ]
            for k in range(0, count, 32):
                yield boards[k : k + 32]

    data = []
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, memories)
    ) as pool:
        for i, block in enumerate(pool.map(train_batch, tasks()), 1):
            data.append(block)
            if i % (count // 32) == 0:
                print(
                    i,
                    ARMS[i // (count // 32) - 1],
                    np.mean(data[-(count // 32) :], axis=(0, 2)).round(4),
                    flush=True,
                )
    values = (
        np.asarray(data)
        .reshape(len(ARMS), -1, len(READERS), 64)
        .transpose(0, 2, 1, 3)
        .reshape(len(ARMS), len(READERS), count, 2)
    )
    with output.open("xb") as f:
        np.savez(f, seed=seed, values=values, arms=ARMS, armies=armies, readers=READERS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=12102)
    train(**vars(p.parse_args()))
