"""Same-board evaluation of a frozen policy with and without branch learning."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from random import Random

import torch

from scripts.counterfactual import Intervention
from scripts.eval_joint_play import select
from scripts.evolve_eval import match
from scripts.front_audit import audit
from scripts.scale_eval import metrics, read
from scripts.scale_play import pool
from junqi.training.storage import append


def init(base, other, head, threshold):
    global actors, layouts
    torch.set_num_threads(1)
    control, own, _ = read(base)
    opponent, enemy, _ = read(other)
    new = deepcopy(control)
    new.search = Intervention(base, head)
    if threshold is not None:
        new.search.threshold = threshold
    actors = dict(new=new, control=control, a=opponent, b=control)
    layouts = dict(a=enemy, b=own)


@torch.no_grad()
def block(job):
    out, seed, i = job
    rng = Random(seed + i)

    def sample(layout):
        return select(
            [pool(rng, "test") for _ in range(16)], layout, [rng.random() for _ in range(16)]
        )

    ours = sample(layouts["b"])
    scores = {}
    boards = []
    for opponent, layout in layouts.items():
        theirs = sample(layout)
        boards.extend([a + b for a, b in zip(ours, theirs, strict=True)])
        folder = out / opponent
        for role in ("control", "new"):
            games = match(ours, theirs, (role, opponent), actors)
            append(folder / f"{i:04}-{role}.jsonl", games)
            scores[opponent + role] = [
                0.5 if r["result"][0] == 2 else int(r["result"][0] == 0) for r in games
            ]
        scores[opponent + "delta"] = [
            n - c
            for n, c in zip(scores[opponent + "new"], scores[opponent + "control"], strict=True)
        ]
    return scores, boards


def run(base, other, head, out, blocks, workers, seed, threshold=None):
    if blocks < 2:
        raise ValueError("need multiple blocks")
    out.mkdir(parents=True, exist_ok=False)
    for k in ("a", "b"):
        (out / k).mkdir()
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(base, other, head, threshold)
    ) as pool_:
        rows = list(pool_.map(block, [(out, seed, i) for i in range(blocks)]))
    if len({tuple(b) for _, boards in rows for b in boards}) != 32 * blocks:
        raise ValueError("duplicate opening")
    summary = {}
    for k in rows[0][0]:
        values = [v for scores, _ in rows for v in scores[k]]
        summary[k] = metrics(values, seed)
        if k.endswith("delta"):
            summary[k].update(better=sum(x > 0 for x in values), worse=sum(x < 0 for x in values))
        else:
            summary[k].update(wins=values.count(1), draws=values.count(0.5), losses=values.count(0))
    for opponent in ("a", "b"):
        for role in ("control", "new"):
            key = opponent + role
            summary[key]["audit"] = audit(sorted((out / opponent).glob(f"*-{role}.jsonl")))
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "other", "head", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--blocks", type=int, default=128)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=431100)
    p.add_argument("--threshold", type=float)
    run(**vars(p.parse_args()))
