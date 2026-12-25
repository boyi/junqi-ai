"""Paired 031, single and multi-world policies on identical held-out openings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch

from junqi.training.storage import append
from scripts.counterfactual import Intervention
from scripts.evolve_eval import match
from scripts.eval_joint_play import select
from scripts.scale_eval import read, metrics
from scripts.scale_play import pool
from scripts.worlds import candidate, net, vector

ROLES = ("control", "single", "multi")


class Policy(Intervention):
    def __init__(self, base, bomb, path):
        super().__init__(base, bomb)
        self.threshold = 0.0
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["base"] != sha256(base.read_bytes()).hexdigest():
            raise ValueError("wrong policy")
        self.cut = state["threshold"]
        self.delta = net()
        self.delta.load_state_dict(state["weights"])

    @torch.no_grad()
    def refine(self, actor, v, prior):
        pair = candidate(v, prior)
        if pair is None:
            return super().refine(actor, v, prior)
        kind, ids = pair
        x = torch.tensor(vector(v, prior, kind, ids), dtype=torch.float32)
        if self.delta(x).item() > self.cut:
            return [float(k == ids[1]) for k in range(len(prior))]
        return prior


def init(base, other, bomb, root, previous=None):
    global players, layouts
    torch.set_num_threads(1)
    b, lb, _ = read(base)
    a, la, _ = read(other)
    layouts = dict(a=la, b=lb)
    players = dict(a=a, b=b)
    for role in ROLES:
        actor = deepcopy(b)
        if role == "control":
            actor.search = Intervention(base, bomb)
            actor.search.threshold = 0.0
        elif role == "single" and previous is not None:
            actor.search = Policy(base, bomb, previous)
        else:
            actor.search = Policy(base, bomb, root / f"{role}.pt")
        players[role] = actor


@torch.no_grad()
def block(job):
    out, i, seed, previous = job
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
            games = match(own, other, (role, opp), players)
            label = "previous" if previous and role == "single" else role
            append(out / f"{i:04}-{opp}-{label}.jsonl", games)
            scores[opp, role] = [(1, 0, 0.5)[r["result"][0]] for r in games]
    return scores, boards


def summarize(rows, seed):
    report = {}
    for group in ("a", "b", "ab"):
        values = {
            role: torch.tensor(
                [[x[opp, role] for opp in group] for x, _ in rows], dtype=torch.float64
            )
            .mean(1)
            .flatten()
            for role in ROLES
        }
        for role, ref in (("single", "control"), ("multi", "control"), ("multi", "single")):
            values[role + "-" + ref] = values[role] - values[ref]
        report[group] = {k: metrics(v.tolist(), seed) for k, v in values.items()}
    return report


def run(base, other, bomb, root, out, blocks, workers, seed, previous=None):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(base, other, bomb, root, previous)
    ) as executor:
        rows = list(
            executor.map(block, [(out, i, seed, previous is not None) for i in range(blocks)])
        )
    if len({b for _, boards in rows for b in boards}) != 32 * blocks:
        raise ValueError("duplicate opening")
    report = summarize(rows, seed)
    if previous is not None:
        report = {
            g: {k.replace("single", "previous"): v for k, v in r.items()} for g, r in report.items()
        }
    (out / "results.json").write_text(json.dumps(report, indent=2))
    print(report["ab"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "other", "bomb", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--blocks", type=int, default=128)
    p.add_argument("--seed", type=int, default=433100)
    p.add_argument("--previous", type=Path, help="Replace single with a previous calibrated model")
    run(**vars(p.parse_args()))
