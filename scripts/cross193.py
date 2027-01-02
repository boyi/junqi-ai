"""Freeze both armies. Cross who plays each army with who moves first."""

import argparse
import json
from pathlib import Path
from random import Random

from junqi.envs.game import deal
from scripts import fresh192, relay_trial
from scripts.fresh192 import games

PAIRS = (("screen", "random"), ("reserve", "random"), ("screen", "reserve"))
SEED = 4501193


def schedule():
    rng = Random(SEED)
    for i, layouts in enumerate(PAIRS * 8):
        b = deal(rng, "test", *layouts)
        for side, army in enumerate((b, games.flip(b))):
            for first in (0, 1):
                yield i, layouts[side], army, first


def checked():
    jobs = list(schedule())
    seen = {h for _, _, b, _ in fresh192.openings() for h in fresh192.check.layout(b)}
    armies = {h for _, _, b, _ in jobs for h in fresh192.check.layout(b)}
    if len(armies) != 2 * (len(jobs) // 4) or armies & seen:
        raise ValueError("repeated half")
    for _, _, b, _ in fresh192.schedule(fresh192.SCHEDULE):
        if armies & fresh192.check.layout(b):
            raise ValueError("previously used half")
    return jobs


def control(job):
    i, layout, b, f = job
    line, score, a, z = games.verified(
        b, f, lambda: (relay_trial.Record(False), games.ev.web.player)
    )
    if a[0].changes != z[0].changes:
        raise ValueError("different plans")
    for change in a[0].changes:
        relay_trial.check(change, b, f, a[0].player)
    return {
        "block": i,
        "layout": layout,
        "board": b,
        "first": f,
        "events": line,
        "score": score,
        "relay": [c[0] for c in a[0].changes],
    }


def read(source):
    with source.open() as f:
        for job, r in zip(schedule(), map(json.loads, f), strict=True):
            if job != tuple(r[k] for k in ("block", "layout", "board", "first")):
                raise ValueError("wrong game or order")
            if games.ev.arena.result(r["board"], r["first"], r["events"]) != r["score"]:
                raise ValueError("wrong score")
            yield r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    games.write(args.output, args.workers, control, checked())
