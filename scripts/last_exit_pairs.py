"""Compare exact and conservative last-piece checks on identical masked turns."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.policy import load_actor
from junqi.search.blockade import reconsider
from scripts.search_arena import identical, play, schedule
from scripts.teach_probe import best

DUELS = {
    "exact": ("exact", "control"),
    "cautious": ("cautious", "control"),
    "direct": ("exact", "cautious"),
}


def initialize(control, exact, cautious):
    setup(control, DUELS, {"exact": exact, "cautious": cautious})


def setup(control, pairs, candidates):
    global actor, comparisons, modes
    comparisons = pairs
    modes = tuple(candidates)
    torch.set_num_threads(1)
    actor = load_actor(control)
    if (
        not actor.search.keep_mobile
        or actor.search.contest is not None
        or actor.search.last_exit is not None
        or actor.search.conditional_rear
    ):
        raise ValueError("expected the 054H control")
    original = torch.load(control, map_location="cpu", weights_only=True)
    for key, path in candidates.items():
        params = torch.load(path, map_location="cpu", weights_only=True)
        if params.pop("last_exit057", None) != key or not identical(original, params):
            raise ValueError("model differs beyond last-exit rule")


def group(item):
    offset, board = item

    @lru_cache(maxsize=1024)
    def choices(view):
        prior = neural_prior(actor, view)
        scores = actor.search.refine(actor, view, prior)
        selected = {"control": best(view, scores)}
        for key in modes:
            selected[key] = best(view, reconsider(view, scores, prior, key))
        return selected

    rows = {}
    for duel, (new, old) in comparisons.items():

        def choose(role, view, new=new, old=old):
            return choices(view)[new if role == "new" else old]

        rows[duel] = [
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
    return rows


def run(control, exact, cautious, out, seed, blocks, workers):
    schedule(
        out, seed, blocks, workers, DUELS, initialize, (control, exact, cautious), group
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("control", "exact", "cautious", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=841601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
