"""Offline swaps. Change only the number of initial full-search replies."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.contrast import ContrastValue, rollout
from junqi.models.policy import load_actor
from junqi.search.commitment import MIN_GAIN, proposal
from scripts.pursuit_pairs import load
from scripts.search_arena import play, schedule
from scripts.teach_probe import best

DEPTHS = {"main": 1, "four": 4}


def setup(base, weights):
    global actor, net
    torch.set_num_threads(1)
    actor = load_actor(base)
    search = actor.search
    if (
        search.engagement is None
        or search.commitment is not None
        or search.contrast is not None
        or search.recheck_entry
    ):
        raise ValueError("expected frozen 061")
    net = ContrastValue()
    net.load_state_dict(load(weights))
    net.eval()


@torch.no_grad()
def reconsider(v, scores, depth):
    plan = proposal(actor, v, best(v, scores))
    if not plan or plan["x"][0] >= 0.8:
        return scores
    try:
        x = rollout(actor, v, plan["moves"], full_through=depth)
    except ArithmeticError:
        return scores
    gain, _ = net(x[None])
    if gain.item() > MIN_GAIN:
        return [float(m == plan["moves"][1]) for m in v.actions]
    return scores


def group(item):
    offset, board = item

    @lru_cache(maxsize=4096)
    def baseline(v):
        return probabilities(actor, v)

    def games(depth):
        def choose(role, v):
            scores = baseline(v)
            if role == "new":
                scores = reconsider(v, scores, depth)
            return best(v, scores)

        return [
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

    return {name: games(depth) for name, depth in DEPTHS.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "weights", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=1011601)
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        DEPTHS,
        setup,
        (args.base, args.weights),
        group,
    )
