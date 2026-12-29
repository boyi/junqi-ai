"""New independent boards to compare the clear approach with both controls."""

import argparse
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.pursuit import accept, clear_support, propose
from junqi.search.tree import Search
from scripts.pursuit_pairs import load, swaps
from scripts.search_arena import identical, schedule
from scripts.teach_probe import best

PAIRS = {"clear": ("clear", "base"), "filter": ("clear", "rush")}


def build(rush, destination):
    payload = load(rush)
    if "clear059" in payload:
        raise ValueError("expected quick pursuit")
    payload["clear059"] = True
    Search(payload)
    with destination.open("xb") as f:
        torch.save(payload, f)


def init(base, rush, clear):
    global actor, model
    torch.set_num_threads(1)
    actor = load_actor(base)
    raw = load(base)
    d = load(clear)
    model = Search(d).pursuit
    if d.pop("clear059", None) is not True or not identical(load(rush), d):
        raise ValueError("different pursuit settings")
    d.pop("pursuit059")
    if d.pop("extend059") is not False or not identical(d, raw):
        raise ValueError("different 058S controls")


def proposals(actor, model, v, dist):
    chosen = dict.fromkeys(("base", "rush", "clear"), best(v, dist))
    plan = propose(model, v, dist)
    if plan and accept(plan, None):
        chosen["rush"] = plan["moves"][1]
        if clear_support(actor.search, v, plan):
            chosen["clear"] = chosen["rush"]
    return chosen, plan


def group(item):
    def evaluate(v):
        return proposals(actor, model, v, probabilities(actor, v))[0]

    return swaps(item, PAIRS, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "rush", "clear", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=891601)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--blocks", type=int, default=2)
    a = p.parse_args()
    schedule(
        a.out,
        a.seed,
        a.blocks,
        a.workers,
        PAIRS,
        init,
        (a.base, a.rush, a.clear),
        group,
    )
