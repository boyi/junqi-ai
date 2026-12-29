"""Play swaps against the control and the previous pursuit policy."""

import argparse
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.arsenal import recommend
from junqi.search.pursuit import reconsider
from junqi.search.tree import Search
from scripts.pursuit_pairs import load, swaps
from scripts.safe_replay import invariant
from scripts.search_arena import identical, schedule
from scripts.teach_probe import best

DUELS = {
    "main": ("joint", "base"),
    "previous": ("joint", "roll"),
    "network": ("joint", "product"),
}


def build(roll, state, out):
    payload = load(roll)
    if "arsenal060" in payload:
        raise ValueError("expected original pursuit")
    payload["arsenal060"] = load(state)
    Search(payload)
    with out.open("xb") as f:
        torch.save(payload, f)


def initialize(base, roll, joint):
    global actor, old, new
    torch.set_num_threads(1)
    actor = load_actor(base)
    data = load(joint)
    new = Search(data)
    if new.arsenal is None or new.ablate_arsenal:
        raise ValueError("missing joint model")
    del data["arsenal060"]
    old = Search(data)
    if not identical(data, load(roll)):
        raise ValueError("different pursuit controls")
    for key in ("pursuit059", "extend059"):
        del data[key]
    if not identical(load(base), data):
        raise ValueError("different base controls")


def proposals(actor, old, new, v, scores):
    original = best(v, scores)
    chosen = {"base": original, "roll": best(v, reconsider(old, actor, v, scores))}
    plans = {}
    for name in ("joint", "product"):
        h = recommend(new, actor, v, scores, ablate=name == "product")
        plans[name] = h
        chosen[name] = h["moves"][1] if h and h["use"] else original
    return chosen, plans


def group(item):
    def evaluate(v):
        return proposals(actor, old, new, v, probabilities(actor, v))[0]

    return swaps(item, DUELS, evaluate)


def inspect(v, models):
    rng = Random(600018 + len(v.history))
    d = {k: invariant(m, v, rng) for k, m in models.items()}
    expected, plans = proposals(
        models["base"], models["roll"].search, models["joint"].search, v, d["base"]
    )
    if any(best(v, s) != expected[k] for k, s in d.items()):
        raise ValueError("divergence did not reproduce")
    return expected, plans


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "roll", "joint", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=911601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    schedule(
        a.out,
        a.seed,
        a.blocks,
        a.workers,
        DUELS,
        initialize,
        (a.base, a.roll, a.joint),
        group,
    )
