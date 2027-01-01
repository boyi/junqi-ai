"""Replace only 140's comparator. The opponent always searches with the unmodified actor."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi import challenge140
from junqi.search import monotone
from scripts import rank_controls as controls

ev = controls.ev


class Trial:
    """The arena uses .actor for the opponent and .step for the tested side."""

    def __init__(self, opponent, policy):
        self.actor = opponent
        self.policy = policy
        if policy.actor.search is opponent.search:
            raise ValueError("opponent shares mutable comparator")

    def step(self, own, seat, first, h, state=None):
        return self.policy.step(own, seat, first, h, state)


def setup(path, mode):
    global candidate
    ev.web.setup()
    weights = json.loads(path.read_text())
    reference = ev.web.player.actor.search.advantage
    if reference != monotone.validate(weights["ridge"], "ridge"):
        raise ValueError("unexpected live parameters")
    candidate = challenge140.load()[1].player
    candidate.actor.search.advantage = monotone.validate(weights[mode], mode)
    if ev.web.player.actor.search.advantage != reference:
        raise ValueError("altered opponent")


@torch.no_grad()
def play(job):
    key, n, b, f = job
    p = Trial(ev.web.player.actor, candidate)
    h, y = controls.play(p, b, f)
    return {"group": key, "game": n, "first": f, "events": h, "score": y}


def run(weights, output, workers, mode):
    print("layouts", controls.layouts(), flush=True)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=setup, initargs=(weights, mode)
        ) as pool,
    ):
        for g in pool.map(play, controls.archive.prev.schedule(controls.FRESH)):
            print(json.dumps(g, separators=(",", ":")), file=out, flush=True)
            if not g["game"] % 8:
                print(g["game"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--mode", choices=monotone.MODES, default="net")
    run(**vars(p.parse_args()))
