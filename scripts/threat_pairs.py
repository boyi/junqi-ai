"""Pair selective reply checks and a separately frozen defensive comparison."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.models.pursuit import routes
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

MODES = {"remote": "069", "full": "069F", "defence": "069D"}
DUELS = {k: (k, "base") for k in ("guarded", *MODES)}


def build(base, guarded, out):
    out.mkdir()
    for mode, tag in MODES.items():
        payload = load(base if mode == "defence" else guarded)
        if "threats069" in payload:
            raise ValueError("expected an unchanged parent")
        payload["threats069"] = mode
        Search(payload)
        with (out / f"{tag}.pt").open("xb") as f:
            torch.save(payload, f)


def setup(base, guarded, folder, reference=None):
    global players, saved
    torch.set_num_threads(1)
    parent = load(guarded)
    core = dict(parent)
    for key in ("contrast063", "tempo065", "bounds066", "recapture067", "breadth068"):
        core.pop(key, None)
    if (
        "threats069" in parent
        or parent.get("breadth068", {}).get("mode") != "guarded"
        or not identical(core, load(base))
    ):
        raise ValueError("expected guarded 068S on 061")
    players = {"base": load_actor(base), "guarded": load_actor(guarded)}
    for mode, tag in MODES.items():
        path = folder / f"{tag}.pt"
        payload = load(path)
        expected = core if mode == "defence" else parent
        if payload.pop("threats069", None) != mode or not identical(payload, expected):
            raise ValueError("unexpected change in threat comparison")
        players[mode] = load_actor(path)
    saved = references(reference)


def eligible(name, v, move):
    if name == "defence":
        return v.board[move[1]] == 0 and move in Guard(v, Evidence(v.history)).hangs
    return move in routes(v)


def group(item):
    return swaps(item, players, saved, DUELS, eligible=eligible)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "guarded", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1411601)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.build:
        build(args.base, args.guarded, args.folder)
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        DUELS,
        setup,
        (args.base, args.guarded, args.folder, args.reference),
        group,
    )
