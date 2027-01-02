"""Screen every control move as if there were no outstanding plans."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import pursuit_check
from scripts import prevent_games, unblock_scan
from scripts import reexposure_games as games


def source(path, previous=None):
    if previous is None:
        for g in games.stream(path):
            if g["group"] not in ("184", "184b"):
                raise ValueError("expected new 182 versus 140 control")
            yield g
        return
    with previous.open() as stream:
        rows = list(map(json.loads, stream))
    unblock_scan.validate(rows, "fresh")
    for g, r in zip(games.stream(path), rows, strict=True):
        if (
            r["key"] != [g["group"], g["game"], 0, g["first"]]
            or r["base"] != g["score"]
            or "ply" in r
            or r["score"] != r["base"]
        ):
            raise ValueError("expected unchanged 182 versus 061 controls")
        yield g


def opportunities(player, own, first, events):
    a = Memory(own, 0, first)
    b = Memory(own[::-1], 1, 1 - first)
    for t, e in enumerate(events):
        if not e[0] and not e[3]:
            v = a.decision()
            if v != b.decision():
                raise ValueError("seat changed inputs")
            change = player.proposal(v, tuple(e[1:3]))
            if change:
                yield t, change
        a.push(e)
        b.push(reverse(e))


def screen(g, *, mode):
    player = pursuit_check.Player(
        prevent_games.incumbent(), games.ev.web.player, mode=mode
    )
    own = private_setup(g["board"], 0)
    hit = next(opportunities(player, own, g["first"], g["events"]), None)
    result = {"key": [g["group"], g["game"], g["first"]], "base": g["score"]}
    if hit:
        result.update(game=g, possible=hit[0])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--mode", choices=pursuit_check.MODES, default="double")
    args = p.parse_args()
    items = list(source(args.control, args.previous))
    games.write(args.output, args.workers, partial(screen, mode=args.mode), items)
