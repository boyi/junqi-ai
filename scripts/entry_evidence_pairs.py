"""Hold the student and value weights fixed and change the public deductions."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

DUELS = {"exact": ("exact", "base"), "leaf": ("leaf", "base")}


def build(candidate, mode, out):
    model = load(candidate)
    if "entry_evidence064" in model:
        raise ValueError("expected original student")
    model["entry_evidence064"] = mode
    Search(model)
    with out.open("xb") as f:
        torch.save(model, f)


def setup(base, candidate, exact, leaf, reference):
    global players, saved
    torch.set_num_threads(1)
    original = load(candidate)
    control = {
        k: t
        for k, t in original.items()
        if k not in ("contrast063", "entry_replies064")
    }
    if not identical(load(base), control) or "entry_replies064" not in original:
        raise ValueError("expected student added to frozen 061")
    for path, mode in [(exact, "ranks"), (leaf, "leaf")]:
        if not identical(load(path), {**original, "entry_evidence064": mode}):
            raise ValueError("expected only the evidence mode to change")
    players = {
        k: load_actor(v) for k, v in (("base", base), ("exact", exact), ("leaf", leaf))
    }
    saved = references(reference)


def group(item):
    return swaps(item, players, saved, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "candidate", "exact", "leaf", "out"):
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
        (args.base, args.candidate, args.exact, args.leaf, args.reference),
        group,
    )
