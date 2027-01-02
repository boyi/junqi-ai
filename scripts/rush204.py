"""Show how an adversary could exploit each original bomb move in actual play."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import rotate
from scripts.certificate204 import examples
from scripts.fresh198 import games, player
from scripts.save_worlds import Prefix


class Rush:
    def __init__(self, start, path):
        self.start = start
        self.path = path

    def step(self, own, seat, first, h, pending):
        # In the canonical view of the defending player, the attacker is on top.
        # Neither the game board nor the defending player's ranks are available.
        relative = len(h) - self.start
        if relative % 2 != 1 or relative >= 2 * len(self.path):
            raise ValueError("unexpected attacking ply")
        turn = relative // 2
        previous = h[-2] if turn > 0 else None
        # The second position has a relay. If the first attacker still stands
        # on K2 after the response, it can already take L2.
        move = self.path[turn]
        if turn == 1 and self.path[0][1] == 51:
            on_gate = rotate((51, 56), 1 - seat)[0]
            response = h[-1]
            if previous[3] in (0, 1) and (response[2] != on_gate or response[3] == 2):
                move = self.path[-1]
        return rotate(move, seat ^ 1), None


def play(args, old, path):
    b, f, h = args
    k = len(h)

    def match():
        return Prefix(player(), h, 0), Prefix(Rush(k, path), h, 1)

    line, score, *_ = games.verified(b, f, match)
    if line[:k] != h or line[k][1:3] != list(old) or score != 0 or len(line) > k + 8:
        raise ValueError("unexpected threat demonstration")
    return line


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x") as dst:
        for setup, old, _, path in examples():
            print(json.dumps(play(setup, old, path)), file=dst)
