"""Colour swaps on fresh boards for tie protection, against both frozen controls."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.policy import load_actor
from junqi.search.opportunity import reconsider
from junqi.search.tree import Search
from scripts.opportunity_pairs import load
from scripts.search_arena import identical, play, schedule
from scripts.teach_probe import best

PAIRS = {"guard": "control", "ties": "select"}


def build(source, destination):
    params = load(source)
    if "protect058" in params:
        raise ValueError("expected plain selective model")
    params["protect058"] = True
    Search(params)
    with destination.open("xb") as f:
        torch.save(params, f)


def init(control, select, guard):
    global actor, models
    torch.set_num_threads(1)
    original = load(control)
    actor = load_actor(control)
    plain = load(select)
    extra = load(guard)
    if extra.pop("protect058", None) is not True or not identical(extra, plain):
        raise ValueError("mismatched tie model")
    if (
        "protect058" in plain
        or plain.pop("replace058", None) is not False
        or plain.pop("opportunity058", None) is None
        or not identical(plain, original)
    ):
        raise ValueError("mismatched control")
    models = {"select": Search(load(select)), "guard": Search(load(guard))}


def group(item):
    offset, board = item

    @lru_cache(maxsize=1024)
    def moves(v):
        prior = neural_prior(actor, v)
        s = actor.search.refine(actor, v, prior)
        choices = {"control": best(v, s)}
        for k, search in models.items():
            choices[k] = best(v, reconsider(search, actor, v, s, prior))
        return choices

    out = {}
    for duel, old in PAIRS.items():

        def choose(role, v, old=old):
            return moves(v)["guard" if role == "new" else old]

        out[duel] = [
            play(
                offset + 2 * p + first + 1,
                board,
                first,
                ("new", "old")[:: 1 - 2 * p],
                choose,
            )
            for p in (0, 1)
            for first in (0, 1)
        ]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("control", "select", "guard", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=871601)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    schedule(
        args.out,
        args.seed,
        1,
        args.workers,
        PAIRS,
        init,
        (args.control, args.select, args.guard),
        group,
    )
