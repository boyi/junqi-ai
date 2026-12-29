"""Compute 065S rollouts before scoring them against the referee's two lines."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import bucket, replay
from junqi.models.contrast import rollout
from junqi.models.policy import load_actor
from junqi.search.commitment import proposal
from junqi.training.branches import decision
from scripts.check_draws import choose
from scripts.contrast_data import join, label
from scripts.pursuit_pairs import load
from scripts.search_arena import identical
from scripts.search_labels import replay_line


def check_parent(base, spatial):
    parent = load(spatial)
    policy = parent.pop("tempo065", {})
    if (
        not isinstance(policy, dict)
        or policy.get("augmented") is not False
        or "contrast063" not in parent
        or not identical(parent, dict(load(base), contrast063=parent["contrast063"]))
    ):
        raise ValueError("expected 065S on the frozen 061 parent")


def setup(base, spatial):
    global original, actor
    torch.set_num_threads(1)
    check_parent(base, spatial)
    original = load_actor(base)
    actor = load_actor(spatial)


@torch.no_grad()
def forecast(base, student, view, moves):
    attack = choose(base, view)
    plan = proposal(base, view, attack)
    if not plan or plan["moves"] != moves or plan["x"][0] >= 0.8:
        raise ValueError("not the original paired decision")
    return rollout(student, view, moves)


def example(job, *, tag):
    row, selected, valid = job
    replay(row)
    b = row["initial"]
    if not all(
        bucket(half) in ([8] if valid else range(8))
        for half in (b[30:], [-i for i in b[:30][::-1]])
    ):
        raise ValueError("invalid split")
    t = selected["t"]
    p = row["events"][t][0]
    if p != selected["p"]:
        raise ValueError("wrong seat")
    view = decision(row, t)
    moves = list(map(tuple, selected["ms"]))
    x = forecast(original, actor, view, moves)
    if p:
        b = [-i for i in b[::-1]]
    for move, line in zip(moves, selected["lines"], strict=True):
        replay_line(b, view, move, line)
    return {
        "key": [tag, selected["idx"], t],
        "x": x.tolist(),
        "full": label(selected["lines"]),
    }


def run(base, spatial, first, second, out, workers):
    out.mkdir(exist_ok=False)
    if min(len(first), len(second)) < 2:
        raise ValueError("each split requires selections and source games")
    seen = set()
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, spatial)
    ) as pool:
        for split in ("train", "valid"):
            with (out / (split + ".jsonl")).open("x") as stream:
                for tag, data in (("old", first), ("new", second)):
                    selected, *sources = data
                    jobs = join(
                        sources, selected / (split + ".jsonl"), split == "valid"
                    )
                    task = partial(example, tag=tag)
                    for n, record in enumerate(pool.map(task, unique(jobs, seen)), 1):
                        print(json.dumps(record), file=stream, flush=True)
                        if n % 32 == 0:
                            print(split, tag, n, flush=True)


def unique(jobs, seen):
    for item in jobs:
        b = tuple(item[0]["initial"])
        y = tuple(-i for i in b[::-1])
        key = min(b, y, mirror(b), mirror(y))
        if key in seen:
            raise ValueError("reused opening")
        seen.add(key)
        yield item


def mirror(board):
    return tuple(x for k in range(0, 60, 5) for x in board[k : k + 5][::-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "spatial", "out"):
        p.add_argument(name, type=Path)
    for name in ("first", "second"):
        p.add_argument("--" + name, type=Path, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
