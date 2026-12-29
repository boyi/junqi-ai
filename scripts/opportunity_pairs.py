"""Compare a change to rank beliefs with selective two-ply decisions."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.policy import load_actor
from junqi.search.opportunity import reconsider
from junqi.search.tree import Search
from scripts.search_arena import identical, play, schedule
from scripts.teach_probe import best

DUELS = {
    "select": ("select", "control"),
    "replace": ("replace", "control"),
    "direct": ("select", "replace"),
}


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def build(control, network, folder):
    data = load(control)
    if "opportunity058" in data or "replace058" in data:
        raise ValueError("expected control")
    state = load(network)
    for name, direct in [("058", False), ("058B", True)]:
        payload = dict(data, opportunity058=state, replace058=direct)
        Search(payload)
        with (folder / (name + ".pt")).open("xb") as f:
            torch.save(payload, f)


def initialize(control, select, replace):
    global actor, models
    torch.set_num_threads(1)
    actor = load_actor(control)
    models = {}
    if (
        not actor.search.keep_mobile
        or actor.search.last_exit
        or actor.search.contest
        or actor.search.opportunity
    ):
        raise ValueError("expected unmodified control")
    original = load(control)
    common = None
    for k, path in [("select", select), ("replace", replace)]:
        d = load(path)
        models[k] = Search(d)
        weights = d.pop("opportunity058", None)
        if (
            weights is None
            or d.pop("replace058", None) is not (k == "replace")
            or not identical(d, original)
        ):
            raise ValueError("different controls")
        if common is not None and not identical(weights, common):
            raise ValueError("different estimators")
        common = weights


def group(item):
    offset, board = item

    @lru_cache(maxsize=2048)
    def options(v):
        prior = neural_prior(actor, v)
        scores = actor.search.refine(actor, v, prior)
        selected = {"control": best(v, scores)}
        for k, search in models.items():
            selected[k] = best(v, reconsider(search, actor, v, scores, prior))
        return selected

    rows = {}
    for duel, (new, old) in DUELS.items():

        def choose(role, view, new=new, old=old):
            return options(view)[new if role == "new" else old]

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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("control", "select", "replace", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=861601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        DUELS,
        initialize,
        (args.control, args.select, args.replace),
        group,
    )
