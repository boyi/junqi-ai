"""Ask 184 to search at the first blind HQ opportunity of each independent game."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, rotate
from junqi.search.advance140 import State
from scripts import save_trial
from scripts.branch_audit import unchanged
from scripts.flag_location_rows import games, swap
from scripts.flag_signal_rows import opportunity


def positions(path):
    with path.open() as source:
        for g in map(json.loads, source):
            if g["key"][0] not in ("stress", "varied"):
                raise ValueError("expected fresh stress games")
            item = opportunity(g)
            if item:
                v, _ = item
                # Discard the fast actor's decision and all subsequent events.
                yield {
                    "key": g["key"],
                    "board": g["board"],
                    "prefix": g["events"][: len(v.history)],
                }


def reference(g):
    b, h = g["board"], g["prefix"]
    f = g["key"][3]
    own = private_setup(b, 0)
    player = save_trial.incumbent()
    move, state = player.step(own, 0, f, h, None)
    return {"key": g["key"], "old": move, "idle": state == State()}


def audit(v, g, row):
    b, h = g["board"], g["prefix"]
    f = g["key"][3]
    for army in (b, swap(b)):
        for args in unchanged(v, army, f, h):
            m, post = save_trial.incumbent().step(*args, None)
            if (
                rotate(m, args[1]) != tuple(row["old"])
                or (post == State()) != row["idle"]
            ):
                raise ValueError("different reference on masked prefix")
            yield args


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("games", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, reference, positions(a.games))
