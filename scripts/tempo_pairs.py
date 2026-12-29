"""Controlled cross-seat comparisons, all against the same 061 search."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

DUELS = {name: (name, "base") for name in ("main", "spatial", "prior", "leaf")}


def build(prior, weights, out, *, augmented):
    original = load(prior)
    if "tempo065" in original:
        raise ValueError("expected the parent model")
    model = dict(original, tempo065={"augmented": augmented, "state": load(weights)})
    Search(model)
    with out.open("xb") as f:
        torch.save(model, f)


def setup(base, prior, leaf, spatial, main, reference):
    global players, saved
    torch.set_num_threads(1)
    old = load(prior)
    parent = old.copy()
    if (
        parent.pop("entry_replies064", {}).get("local") is not False
        or "contrast063" not in parent
        or not identical(parent, dict(load(base), contrast063=parent["contrast063"]))
        or not identical(load(leaf), dict(old, entry_evidence064="leaf"))
    ):
        raise ValueError("expected the matching 061, 064 and 064P models")
    for path, augmented in ((spatial, False), (main, True)):
        model = load(path)
        entry = model.pop("tempo065", None)
        if (
            not isinstance(entry, dict)
            or entry.get("augmented") is not augmented
            or not identical(model, parent)
        ):
            raise ValueError("expected only the designated tempo policy to differ")
    players = {
        k: load_actor(p)
        for k, p in {
            "base": base,
            "prior": prior,
            "leaf": leaf,
            "spatial": spatial,
            "main": main,
        }.items()
    }
    saved = references(reference)


def group(item):
    return swaps(item, players, saved, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "prior", "leaf", "spatial", "main", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1061601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    schedule(
        a.out,
        a.seed,
        a.blocks,
        a.workers,
        DUELS,
        setup,
        (a.base, a.prior, a.leaf, a.spatial, a.main, a.reference),
        group,
    )
