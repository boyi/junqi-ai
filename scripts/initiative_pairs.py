"""Play each 074 policy and its 073T parent from both seats and starts."""

import argparse
from pathlib import Path

from scripts import refuge_pairs
from scripts.search_arena import schedule

DUELS = {key: (key, "base") for key in ("tie", "floor", "late", "initiative")}


SUPPLEMENT = {key: (key, "base") for key in ("tie", "calibrated")}


def setup(base, folder, reference=None, modes=tuple(DUELS)):
    global players, active
    active = {key: (key, "base") for key in modes}
    refuge_pairs.setup(base, folder, reference, modes)
    players = refuge_pairs.players


def group(item):
    return refuge_pairs.compare(item, players, refuge_pairs.saved, active)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "folder", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--seed", type=int, default=1911601)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    schedule_modes = SUPPLEMENT if args.supplement else DUELS
    if args.build:
        refuge_pairs.build(args.base, args.folder, schedule_modes)
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        schedule_modes,
        setup,
        (args.base, args.folder, args.reference, tuple(schedule_modes)),
        group,
    )
