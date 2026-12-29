"""Confirmation of both checks together, on a separate set of boards."""

import argparse
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.pursuit import reconsider
from junqi.search.tree import Search
from scripts.pursuit_pairs import load, swaps
from scripts.search_arena import identical, schedule
from scripts.teach_probe import best

DUEL = {"hybrid": ("hybrid", "base")}


def build(roll, path):
    d = load(roll)
    if "clear059" in d or d.get("extend059") is not True:
        raise ValueError("expected pursuit with lookahead")
    d["clear059"] = True
    Search(d)
    with path.open("xb") as f:
        torch.save(d, f)


def initialize(base, path):
    global actor, search
    torch.set_num_threads(1)
    actor = load_actor(base)
    data = load(path)
    search = Search(data)
    if not (search.clear_raid and search.follow_raid):
        raise ValueError("missing joint checks")
    for key in ("pursuit059", "extend059", "clear059"):
        del data[key]
    if not identical(load(base), data):
        raise ValueError("different baseline")


def group(item):
    def evaluate(v):
        scores = probabilities(actor, v)
        return {
            "base": best(v, scores),
            "hybrid": best(v, reconsider(search, actor, v, scores)),
        }

    return swaps(item, DUEL, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "hybrid", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=901601)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--blocks", type=int, default=2)
    a = p.parse_args()
    schedule(
        a.out, a.seed, a.blocks, a.workers, DUEL, initialize, (a.base, a.hybrid), group
    )
