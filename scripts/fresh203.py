"""Fresh paired evaluation. Keep 191 for both the control and all continuations."""

import argparse
from pathlib import Path

from junqi.search.retaliate203 import Player
from scripts import forks202, fresh202
from scripts.fresh198 import games

SEED = 4501203


def openings():
    return fresh202.openings(SEED)


def schedule():
    rows = fresh202.schedule(SEED)
    previous = {
        k for _, b, _ in fresh202.openings() for k in fresh202.fresh192.check.layout(b)
    }
    if any(previous & fresh202.fresh192.check.layout(b) for _, b, _ in rows):
        raise ValueError("used by 202")
    return rows


def run(job):
    return forks202.run(job, Player)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, schedule())
