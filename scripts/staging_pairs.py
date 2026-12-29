"""Prospective and last-moment bomb decisions, all on exactly the same 061."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.staging import eligible
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

VERSIONS = {"paired": "070", "risk": "070R", "withdraw": "070W"}
DUELS = {k: (k, "base") for k in VERSIONS}


def build(base, weights, out):
    out.mkdir()
    core = load(base)
    if "staging070" in core:
        raise ValueError("expected unmodified parent")
    for name, tag in VERSIONS.items():
        extra = {"mode": name}
        if name != "withdraw":
            extra["model"] = load(weights)
        payload = {**core, "staging070": extra}
        Search(payload)
        with (out / (tag + ".pt")).open("xb") as f:
            torch.save(payload, f)


def setup(base, folder, reference=None):
    global players, saved
    torch.set_num_threads(1)
    players = {"base": load_actor(base)}
    core = load(base)
    model = None
    for mode, tag in VERSIONS.items():
        path = folder / (tag + ".pt")
        payload = load(path)
        spec = payload.pop("staging070")
        if spec["mode"] != mode or not identical(payload, core):
            raise ValueError("invalid staging comparison")
        if mode != "withdraw":
            if model is not None and not identical(model, spec["model"]):
                raise ValueError("inconsistent exchange predictors")
            model = spec["model"]
        players[mode] = load_actor(path)
    saved = references(reference)


def group(item):
    return swaps(item, players, saved, DUELS, eligible=eligible)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "weights", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1461601)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.build:
        build(args.base, args.weights, args.folder)
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        DUELS,
        setup,
        (args.base, args.folder, args.reference),
        group,
    )
