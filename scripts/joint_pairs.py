"""Balance both seats and initiative for each policy against the 061 control."""

import argparse
from pathlib import Path

from scripts import refuge_pairs
from scripts.search_arena import schedule

VERSIONS = {"common": "072", **refuge_pairs.EXTENDED}
DUELS = {mode: (mode, "base") for mode in VERSIONS}


def comparison(extra=False, tie=False):
    duels = DUELS.copy()
    if extra:
        duels["guarded"] = ("guarded", "base")
    if tie:
        duels["tie"] = ("tie", "base")
    return duels


def setup(base, folder, reference=None, modes=tuple(VERSIONS)):
    global players
    refuge_pairs.setup(base, folder, reference, modes)
    players = refuge_pairs.players


def group(item):
    return refuge_pairs.compare(
        item,
        players,
        refuge_pairs.saved,
        {k: (k, "base") for k in players if k != "base"},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--guarded", action="store_true")
    p.add_argument("--tie", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1711601)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    duels = comparison(args.guarded, args.tie)
    if args.build:
        refuge_pairs.build(args.base, args.folder, duels)
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        duels,
        setup,
        (args.base, args.folder, args.reference, tuple(duels)),
        group,
    )
