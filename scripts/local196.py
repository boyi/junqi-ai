"""Ablate repeated retreats and protect counterattacks. One instance per game."""

import argparse
from pathlib import Path

from junqi.search import last_exit
from scripts import exit195
from scripts.fresh192 import games

Cover = last_exit.Cover


class Player(last_exit.Player):
    """Only the first qualifying retreat. The remaining plan stays with 194."""

    alternatives = staticmethod(last_exit.local)

    def __init__(self, base):
        super().__init__(base)
        self.used = False

    def step(self, own, seat, first, h, pending=None):
        if self.used:
            return self.base.step(own, seat, first, h, pending)
        a, state = super().step(own, seat, first, h, pending)
        if isinstance(state, Cover):
            self.used = True
        return a, state


class Policy:
    Cover = Cover
    Player = Player


def play(job):
    return exit195.play(job, rule=Policy, proposal=last_exit.local)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("controls", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, play, exit195.both(a.controls, a.confirm))
