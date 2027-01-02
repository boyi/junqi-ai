"""Play both orientations from the opening against the same fixed 191 opponent."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from random import Random

from junqi.envs.game import deal
from junqi.search import axis
from scripts import fresh199, scenario199
from scripts.fresh198 import STYLES, fresh192, games, player

SEED = 4501200


@lru_cache(maxsize=1)
def schedule():
    rng = Random(SEED)
    seen = set()
    rows = []
    for i, a in enumerate(STYLES):
        for j, b in enumerate(STYLES):
            board = deal(rng, "test", a, b)
            seen.update(fresh192.check.layout(board))
            for f in (0, 1):
                for mirrored in (False, True):
                    rows.append(((i * len(STYLES) + j, f, mirrored), board))
    if len(rows) != 144 or len(seen) != 72:
        raise ValueError("duplicate half")
    fresh199.check(seen)
    for _, _, b, _ in fresh199.openings():
        if seen & fresh192.check.layout(b):
            raise ValueError("reused a 199 formation")
    for split in scenario199.SPLITS:
        for _, _, a, b, _ in scenario199.schedule(split):
            if any(seen & fresh192.check.layout(t) for t in (a, b)):
                raise ValueError("reused a drill formation")
    return rows


class Trace:
    def __init__(self, base, select):
        self.player = axis.Player(base, select)
        self.plans = []

    def step(self, *args):
        m, state = self.player.step(*args)
        self.plans.append(state)
        return m, state


def run(item):
    key, b = item
    _, first, mirrored = key
    select = axis.opposite if mirrored else axis.native

    def make():
        return Trace(player(), select), player()

    h, y, a, w = games.verified(b, first, make)
    if a[0].plans != w[0].plans:
        raise ValueError("rotation altered the plan")
    return {"key": key, "events": h, "score": y}


def read(source):
    with source.open() as src:
        for (k, b), r in zip(schedule(), map(json.loads, src), strict=True):
            if (
                r["key"] != list(k)
                or games.ev.arena.result(b, k[1], r["events"]) != r["score"]
            ):
                raise ValueError("unexpected trial")
            yield k, b, r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, schedule())
    print("verified", sum(1 for _ in read(a.output)))
