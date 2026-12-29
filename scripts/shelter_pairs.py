"""Paired, seat- and initiative-balanced comparisons against the frozen 061."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.shelter import candidates, restore
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

VERSIONS = {"learned": "071", "risk": "071P", "short": "071V"}
DUELS = {mode: (mode, "base") for mode in VERSIONS}


def build(base, weights, folder, modes=tuple(VERSIONS)):
    folder.mkdir(exist_ok=True)
    control = load(base)
    if "shelter071" in control:
        raise ValueError("expected unmodified control")
    for mode in modes:
        spec = {"mode": mode}
        if mode == "learned":
            spec["weights"] = load(weights)
        model = {**control, "shelter071": spec}
        Search(model)
        with (folder / (VERSIONS[mode] + ".pt")).open("xb") as f:
            torch.save(model, f)


def setup(base, folder, reference=None, modes=tuple(VERSIONS)):
    global players, saved
    torch.set_num_threads(1)
    players = {"base": load_actor(base)}
    control = load(base)
    for mode in modes:
        path = folder / (VERSIONS[mode] + ".pt")
        data = load(path)
        restored, _ = restore(data.pop("shelter071"))
        if restored != mode or not identical(control, data):
            raise ValueError("expected a frozen control with only shelter enabled")
        players[mode] = load_actor(path)
    saved = references(reference)


def compare(item, actors, reference, duels):
    @lru_cache(maxsize=512)
    def possible(v, m):
        return bool(candidates(v, m))

    def eligible(mode, v, m):
        return possible(v, m)

    return swaps(item, actors, reference, duels, eligible=eligible)


def group(item):
    return compare(item, players, saved, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "weights", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1511601)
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
