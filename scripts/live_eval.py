"""Identical test openings and initiatives across three frozen policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from random import Random
import torch
from junqi.training.storage import append
from scripts.eval_joint_play import select
from scripts.evolve_eval import match
from scripts.live_belief import Live
from scripts.scale_eval import read, metrics
from scripts.scale_play import pool
from scripts.world_eval import Policy

ROLES = ("baseline", "uniform", "learned")


def init(base, other, bomb, previous, root):
    global actors, layouts
    torch.set_num_threads(1)
    b, lb, _ = read(base)
    a, la, _ = read(other)
    actors = dict(a=a, b=b)
    layouts = dict(a=la, b=lb)
    for role in ROLES:
        actor = deepcopy(b)
        actor.search = (
            Policy(base, bomb, previous)
            if role == "baseline"
            else Live(base, bomb, previous, root, role)
        )
        actors[role] = actor


@torch.no_grad()
def block(job):
    i, out, seed = job
    rng = Random(seed + i)

    def sample(layout):
        return select(
            [pool(rng, "test") for _ in range(16)], layout, [rng.random() for _ in range(16)]
        )

    own = sample(layouts["b"])
    scores = {}
    boards = []
    for opp, layout in layouts.items():
        other = sample(layout)
        boards.extend(tuple(a + b) for a, b in zip(own, other, strict=True))
        for role in ROLES:
            games = match(own, other, (role, opp), actors)
            append(out / f"{i:04}-{opp}-{role}.jsonl", games)
            scores[opp, role] = [(1, 0, 0.5)[r["result"][0]] for r in games]
    return scores, boards


def summary(rows, seed):
    report = {}
    for group in ("a", "b", "ab"):
        values = {
            k: torch.tensor([[s[o, k] for o in group] for s, _ in rows], dtype=torch.float64)
            .mean(1)
            .flatten()
            for k in ROLES
        }
        for a, b in (("uniform", "baseline"), ("learned", "baseline"), ("learned", "uniform")):
            values[f"{a}-{b}"] = values[a] - values[b]
        report[group] = {k: metrics(v.tolist(), seed) for k, v in values.items()}
    return report


def run(base, other, bomb, previous, root, out, workers, blocks, seed):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(base, other, bomb, previous, root)
    ) as executor:
        rows = list(executor.map(block, [(i, out, seed) for i in range(blocks)]))
    if len({b for _, boards in rows for b in boards}) != blocks * 32:
        raise ValueError("duplicate openings")
    results = summary(rows, seed)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(results["ab"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "other", "bomb", "previous", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--blocks", type=int, default=128)
    p.add_argument("--seed", type=int, default=436100)
    run(**vars(p.parse_args()))
