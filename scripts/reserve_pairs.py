"""Isolate formation strength, with the same frozen AI in both seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean

import torch

from junqi.envs.game import deal, replay
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append
from scripts.scale_eval import metrics


def init(path):
    global actors
    torch.set_num_threads(1)
    fixed = load_actor(path)
    actors = {"reserve": fixed, "screen": fixed}


def batch(job):
    index, out, seed = job
    rng = Random(seed + index)
    tables = []
    for i in range(16):
        layouts = ("reserve", "screen") if i % 2 == 0 else ("screen", "reserve")
        board = deal(rng, "test", *layouts)
        for first in (0, 1):
            tables.append(Table(len(tables) + 1, board.copy(), first, layouts))
    play(tables, actors, rng)
    data = [t.record() for t in tables]
    for record in data:
        replay(record)
    append(out / f"{index:03}.jsonl", data)
    return [0.5 if t.result[0] == 2 else int(t.players[t.result[0]] == "reserve") for t in tables]


def run(model, out, blocks, workers, seed):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model,)) as pool:
        rows = list(pool.map(batch, [(k, out, seed) for k in range(blocks)]))
    values = [v for row in rows for v in row]
    result = metrics(values, seed)
    result.update(wins=values.count(1), draws=values.count(0.5), losses=values.count(0))
    for name, ids in (("first", (0, 3)), ("second", (1, 2)), ("red", (0, 1)), ("black", (2, 3))):
        result[name] = mean(v for i, v in enumerate(values) if i % 4 in ids)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=443000)
    run(**vars(p.parse_args()))
