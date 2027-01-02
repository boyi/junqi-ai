"""Frozen 181 against the 061 opponent on independent held-out starts."""

import argparse
from pathlib import Path

from junqi.search import encircle, mine_guard
from scripts import mine_guard_rival
from scripts import reexposure_games as games


def players():
    incumbent = mine_guard.Player(encircle.Player(games.ev.web.player), recheck=True)
    return incumbent, mine_guard_rival.Rival()


def reference(job):
    key, n, b, f = job
    h, y, *_ = games.verified(b, f, players)
    return {"group": key, "game": n, "board": b, "first": f, "events": h, "score": y}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    games.write(args.output, args.workers, reference, games.jobs(games.UNBLOCK))
