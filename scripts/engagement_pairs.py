"""Compare a single root posterior replacement with frozen 060."""

import argparse
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule
from scripts.teach_probe import best

DUELS = {"main": ("candidate", "base")}


def build(base, weights, out, *, recheck=False):
    payload = load(base)
    if "engagement061" in payload:
        raise ValueError("expected unmodified control")
    payload["engagement061"] = load(weights)
    if recheck:
        payload["recheck061"] = True
    Search(payload)
    with out.open("xb") as f:
        torch.save(payload, f)


def setup(base, candidate):
    global players
    torch.set_num_threads(1)
    data = load(candidate)
    if "engagement061" not in data:
        raise ValueError("missing engagement network")
    Search(data)
    del data["engagement061"]
    data.pop("recheck061", None)
    if not identical(load(base), data):
        raise ValueError("control mismatch")
    players = {
        k: load_actor(v) for k, v in {"base": base, "candidate": candidate}.items()
    }


def group(item):
    from functools import lru_cache

    from scripts.search_arena import play

    offset, board = item

    # The models now commonly diverge before the endgame. Avoid evaluating
    # both policies after every divergence, and never cache across players.
    @lru_cache(maxsize=2048)
    def choose(role, v):
        actor = players["candidate" if role == "new" else "base"]
        return best(v, probabilities(actor, v))

    return {
        "main": [
            play(
                offset + 2 * side + first + 1,
                board,
                first,
                ("new", "old")[:: 1 - 2 * side],
                choose,
            )
            for side in (0, 1)
            for first in (0, 1)
        ]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "candidate", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=931601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        DUELS,
        setup,
        (args.base, args.candidate),
        group,
    )
