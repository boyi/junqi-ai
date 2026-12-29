"""Play a separate protected variant against 061 with fresh, masked decisions."""

import argparse
from functools import lru_cache
from pathlib import Path

from junqi.agents.inference import probabilities
from junqi.search.shield_defence import reconsider
from scripts import shield_pairs
from scripts.crossed_pairs import SEED, boards, run
from scripts.search_arena import play
from scripts.teach_probe import best


def selector(actors):
    @lru_cache(maxsize=4096)
    def pick(name, v):
        if name == "guard":
            return reconsider(v, pick("full", v), lambda u: pick("old", u))
        return best(v, probabilities(actors[name], v))

    return pick


def group(item):
    _, _, i, j, board = item
    choose = selector(shield_pairs.actors)
    rows = [
        play(
            4 * j + 2 * side + first + 1,
            board,
            first,
            ("guard", "old")[:: 1 - 2 * side],
            choose,
        )
        for side in (0, 1)
        for first in (0, 1)
    ]
    return i, j, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "weights", "full", "prior", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(
        args.output,
        list(boards(args.seed, args.blocks)),
        group,
        shield_pairs.setup,
        (args.base, args.weights, args.full, args.prior),
        args.workers,
    )
