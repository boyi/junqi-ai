"""Generate held-out 182 versus 140 controls with both seats verified."""

import argparse
from pathlib import Path

from junqi.search import encircle, unblock
from scripts import reexposure_games as games


def incumbent():
    return unblock.Player(encircle.Player(games.ev.web.player))


def players():
    return incumbent(), games.ev.web.player


def reference(job):
    key, n, b, f = job
    h, y, *_ = games.verified(b, f, players)
    return {"group": key, "game": n, "board": b, "first": f, "events": h, "score": y}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    group = games.PREVENT_CONFIRM if args.confirm else games.PREVENT
    games.write(args.output, args.workers, reference, games.jobs(group))
