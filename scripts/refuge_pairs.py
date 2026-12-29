"""Paired, seat- and initiative-balanced comparisons against the frozen 061."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.refuge import INITIATIVE, RESERVE, alternatives
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

VERSIONS = {"common": "072", "immediate": "072I", "separate": "072X"}
EXTENDED = {"joint": "073J", "reserve": "073R", "follow": "073"}
NAMES = {
    **VERSIONS,
    **EXTENDED,
    "guarded": "073G",
    "tie": "073T",
    "floor": "074F",
    "late": "074L",
    "initiative": "074",
    "calibrated": "074S",
}
DUELS = {mode: (mode, "base") for mode in VERSIONS}


def build(base, folder, modes=tuple(VERSIONS)):
    folder.mkdir(exist_ok=True)
    control = load(base)
    if "refuge072" in control:
        raise ValueError("expected unmodified control")
    for mode in modes:
        model = {**control, "refuge072": mode}
        Search(model)
        with (folder / (NAMES[mode] + ".pt")).open("xb") as f:
            torch.save(model, f)


def setup(base, folder, reference=None, modes=tuple(VERSIONS)):
    global players, saved
    torch.set_num_threads(1)
    players = {"base": load_actor(base)}
    control = load(base)
    for mode in modes:
        path = folder / (NAMES[mode] + ".pt")
        data = load(path)
        restored = data.pop("refuge072")
        if restored != mode or not identical(control, data):
            raise ValueError("expected a frozen control with only refuge enabled")
        players[mode] = load_actor(path)
    saved = references(reference)


def compare(item, actors, reference, duels):
    @lru_cache(maxsize=512)
    def possible(mode, v, m):
        return bool(alternatives(v, m, mode))

    def eligible(mode, v, m):
        # A follow-up requires a previous deviation from the control.
        # The first deviation on a cached prefix must start a new plan.
        if mode in INITIATIVE:
            from junqi.search.initiative import targets

            return bool(targets(v)) or possible("reserve", v, m)
        return possible("reserve" if mode in RESERVE else "common", v, m)

    return swaps(item, actors, reference, duels, eligible=eligible)


def group(item):
    return compare(item, players, saved, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1611601)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.build:
        build(args.base, args.folder)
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
