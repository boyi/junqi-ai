"""Build 076 from frozen 075 and play the same swaps against 061."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.afterstate_pairs import load
from scripts.commitment_pairs import swaps
from scripts.search_arena import identical, schedule

DUELS = {"repeat": ("repeat", "base")}


def checked(base, parent):
    data = load(parent)
    if "afterstate075" not in data or not identical(
        {k: v for k, v in data.items() if k != "afterstate075"}, load(base)
    ):
        raise ValueError("expected only the 075 critic over 061")
    if "resample076" in data:
        raise ValueError("already resampling")
    data["resample076"] = True
    Search(data)
    return data


def build(base, parent, model):
    data = checked(base, parent)
    with model.open("xb") as f:
        torch.save(data, f)


def setup(base, parent, model):
    global players
    torch.set_num_threads(1)
    if not identical(load(model), checked(base, parent)):
        raise ValueError("unexpected change to resampled policy")
    players = {"base": load_actor(base), "repeat": load_actor(model)}


def group(item):
    return swaps(item, players, {}, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "parent", "model", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=2211601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    paths = (args.base, args.parent, args.model)
    build(*paths)
    schedule(
        args.output,
        args.seed,
        args.blocks,
        args.workers,
        tuple(DUELS),
        setup,
        paths,
        group,
    )
