"""Propose the swap before seeing who starts, an opponent or any game outcomes."""

import argparse
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import deal
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import open195
from scripts.fresh192 import games

SEEDS = (19551, 19552)


def exchange(half):
    if len(half) != 30 or half[27] != 10 or not 2 <= half[22] <= 9:
        raise ValueError("expected own trapped half")
    result = list(half)
    result[22], result[27] = result[27], result[22]
    return result


def opponents(seed):
    rng = Random(seed)
    for layout in open195.RIVALS * 4:
        yield deal(rng, "train", "random", layout)[:30]


@torch.no_grad()
def forecast(actor, half, seed):
    """Two openings, same training opponent, both initiatives. Only the referee sees both."""
    changed = exchange(half)
    sims = []
    for rival in opponents(seed):
        for first in (0, 1):
            for own in (half, changed):
                board = rival + list(own)
                sims.append(Simulation(games.flip(board) if first else board, ()))
    scores = finish(actor, sims)
    total = 0
    for k in range(0, len(scores), 4):
        old, new, against_old, against_new = scores[k : k + 4]
        total += (new - old) + (against_old - against_new)
    return total


def choose(panels):
    if len(panels) != 2:
        raise ValueError("two panels required")
    return min(panels) > 0


def run(job):
    i, half = job
    actor = games.ev.web.player.actor
    panels = [forecast(actor, half, seed) for seed in SEEDS]
    return {"block": i, "half": half, "panels": panels, "swap": choose(panels)}


def jobs(confirm=False):
    for i, swapped, b, f in open195.schedule(confirm):
        if not swapped and not f:
            yield i, b[30:]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    games.write(a.output, a.workers, run, jobs(a.confirm))
