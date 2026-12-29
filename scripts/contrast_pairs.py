"""Play swaps against 061 with identical inputs and different training labels."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

DUELS = {
    "main": ("candidate", "base"),
    "fast": ("fast", "base"),
    "robust": ("robust", "base"),
}


def build(base, weights, out, *, confirm=False):
    payload = load(base)
    if "contrast063" in payload:
        raise ValueError("expected unmodified 061")
    payload["contrast063"] = load(weights)
    if confirm:
        payload["confirm063"] = True
    Search(payload)
    with out.open("xb") as stream:
        torch.save(payload, stream)


def setup(base, candidate, fast, robust, reference):
    global players, saved
    torch.set_num_threads(1)
    initial = load(base)
    for path in (candidate, fast):
        data = load(path)
        if "contrast063" not in data:
            raise ValueError("missing contrast weights")
        del data["contrast063"]
        if not identical(initial, data):
            raise ValueError("expected only contrast weights to differ")
    if not identical(load(robust), {**load(candidate), "confirm063": True}):
        raise ValueError("confirmation must reuse the full-search weights")
    players = {
        k: load_actor(v)
        for k, v in {
            "base": base,
            "candidate": candidate,
            "fast": fast,
            "robust": robust,
        }.items()
    }
    saved = references(reference)


def group(item):
    return swaps(item, players, saved, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "candidate", "fast", "robust", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=991601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        DUELS,
        setup,
        (args.base, args.candidate, args.fast, args.robust, args.reference),
        group,
    )
