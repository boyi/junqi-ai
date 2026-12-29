"""Matched tests of route-aware, local and unmodified paired continuations."""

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
    "local": ("local", "base"),
    "prior": ("prior", "base"),
}


def build(prior, weights, out):
    payload = load(prior)
    if "entry_replies064" in payload:
        raise ValueError("expected the original 063")
    payload["entry_replies064"] = load(weights)
    Search(payload)
    with out.open("xb") as f:
        torch.save(payload, f)


def setup(base, prior, candidate, local, reference):
    global players, saved
    torch.set_num_threads(1)
    original = load(prior)
    if "contrast063" not in original or not identical(
        original, {**load(base), "contrast063": original["contrast063"]}
    ):
        raise ValueError("expected 063 to add only the paired value model")
    for path, flag in ((candidate, False), (local, True)):
        payload = load(path)
        relay = payload.pop("entry_replies064", None)
        if (
            not isinstance(relay, dict)
            or relay.get("local") is not flag
            or not identical(payload, original)
        ):
            raise ValueError("expected only the designated reply policy to differ")
    players = {
        name: load_actor(path)
        for name, path in zip(
            ("base", "prior", "candidate", "local"),
            (base, prior, candidate, local),
            strict=True,
        )
    }
    saved = references(reference)


def group(item):
    return swaps(item, players, saved, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "prior", "candidate", "local", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1031601)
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
        (args.base, args.prior, args.candidate, args.local, args.reference),
        group,
    )
