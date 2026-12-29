"""Play a frozen afterstate critic against its 061 parent in both seats."""

import argparse
from pathlib import Path

import torch

from junqi.models.afterstate import Afterstate
from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.commitment_pairs import swaps
from scripts.search_arena import identical, schedule


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def build(base, output, critic=None):
    if critic is None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(75041)
            state = Afterstate().state_dict()
    else:
        state = load(critic)
    data = load(base)
    if "afterstate075" in data:
        raise ValueError("expected unmodified parent")
    data["afterstate075"] = state
    Search(data)
    with output.open("xb") as f:
        torch.save(data, f)


def setup(base, model, tag):
    global players, duels
    torch.set_num_threads(1)
    candidate = load(model)
    if "afterstate075" not in candidate:
        raise ValueError("missing critic")
    candidate.pop("afterstate075")
    if not identical(candidate, load(base)):
        raise ValueError("parent changed")
    players = {"base": load_actor(base), tag: load_actor(model)}
    duels = {tag: (tag, "base")}


def group(item):
    return swaps(item, players, {}, duels)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "model", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--critic", type=Path)
    p.add_argument("--seed", type=int, default=2111601)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    mode = "learned" if args.critic else "early"
    build(args.base, args.model, args.critic)
    schedule(
        args.output,
        args.seed,
        args.blocks,
        args.workers,
        (mode,),
        setup,
        (args.base, args.model, mode),
        group,
    )
