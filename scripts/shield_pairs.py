"""Run 077 and an opening-prior ablation against 061 on the same crossed halves."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.shield import targets
from junqi.search.tree import Search
from scripts.afterstate_pairs import load
from scripts.crossed_pairs import SEED, boards, run
from scripts.search_arena import identical, play
from scripts.teach_probe import best


def candidate(base, weights, *, prior_only=False):
    model = load(base)
    if "shield077" in model or "shield_prior077" in model:
        raise ValueError("expected an unmodified parent")
    model["shield077"] = load(weights)
    if prior_only:
        model["shield_prior077"] = True
    Search(model)
    return model


def build(base, weights, output, *, prior_only=False):
    payload = candidate(base, weights, prior_only=prior_only)
    with output.open("xb") as f:
        torch.save(payload, f)


def setup(base, weights, full, prior):
    global actors
    torch.set_num_threads(1)
    for path, flag in ((full, False), (prior, True)):
        if not identical(load(path), candidate(base, weights, prior_only=flag)):
            raise ValueError("unexpected change to parent model")
    actors = {
        "old": load_actor(base),
        "full": load_actor(full),
        "prior": load_actor(prior),
    }


def group(item):
    _, _, i, j, board = item

    @lru_cache(maxsize=4096)
    def predict(name, v):
        return best(v, probabilities(actors[name], v))

    def choose(role, v):
        # Both extensions are a strict no-op if no rear target exists.
        # Nothing from the referee (including the two families) enters the key.
        return predict(role if role == "old" or targets(v) else "old", v)

    rows = []
    for name in ("full", "prior"):
        for side in (0, 1):
            for first in (0, 1):
                roles = (name, "old")[:: 1 - 2 * side]
                rows.append(
                    play(4 * j + 2 * side + first + 1, board, first, roles, choose)
                )
    return i, j, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "weights", "full", "prior", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    build(args.base, args.weights, args.full)
    build(args.base, args.weights, args.prior, prior_only=True)
    run(
        args.output,
        list(boards(args.seed, args.blocks)),
        group,
        setup,
        (args.base, args.weights, args.full, args.prior),
        args.workers,
    )
