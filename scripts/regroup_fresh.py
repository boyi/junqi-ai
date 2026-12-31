"""Unselected full searched games with both initiatives on a separate random stream."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts import formation_eval as formations
from scripts import regroup_search as search
from scripts.flag_probe_trial import play


def schedule(pools, seed, count):
    _, rivals, armies = formations.scenarios(
        seed, count, json.loads(pools.read_text()), "test"
    )
    boards = {key: formations.boards(half, rivals) for key, half in armies.items()}
    for n in range(count):
        for name, positions in boards.items():
            for first in (0, 1):
                yield n, name, positions[n], first


@torch.no_grad()
def match(job):
    n, name, board, first = job
    a = play(search.reserve.player, board, first, 0)
    b = play(search.reserve.player, board, first, 1)
    if a != b:
        raise ValueError("124 changed with seat")
    events, score = a
    row = {
        "n": n,
        "name": name,
        "board": board,
        "first": first,
        "events": events,
        "score": score,
    }
    result = search.compare(row, verified=True)
    result.update(board=board, events=events)
    return result


def run(output, pools, seed, count, workers):
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=search.setup) as pool,
    ):
        for r in pool.map(match, schedule(pools, seed, count)):
            print(json.dumps(r), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--pools", type=Path, default=Path("configs/formation121.json"))
    p.add_argument("--seed", type=int, default=4501125)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
