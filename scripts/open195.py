"""A matched opening experiment. Swap just the reserve bomb and the officer in its way."""

import argparse
import json
from pathlib import Path
from random import Random

from junqi._engine import formation

from junqi.envs.game import bucket, deal
from scripts import cross193, fresh192, rail194, relay_trial
from scripts.fresh192 import games

SEED = 4501195
CONFIRM = 4502195
BLOCKS = 24
RIVALS = ("random", "screen", "reserve")


def pair(rng):
    while True:
        a = formation(rng.getrandbits(64), 0)[30:]
        if a[27] != 10 or not 2 <= a[22] <= 9 or bucket(a) != 9:
            continue
        b = list(a)
        b[27], b[22] = a[22], a[27]
        if bucket(b) == 9:
            return a, b


def schedule(confirm=False):
    rng = Random(CONFIRM if confirm else SEED)
    for block in range(BLOCKS):
        other = deal(rng, "test", "random", RIVALS[block % 3])[:30]
        for swapped, army in enumerate(pair(rng)):
            for first in (0, 1):
                yield block, swapped, other + army, first


def checked(confirm=False):
    jobs = list(schedule(confirm))
    armies = {half for _, _, b, _ in jobs for half in fresh192.check.layout(b)}
    if len(armies) != 3 * BLOCKS:
        raise ValueError("repeated army")
    for rows in (
        schedule() if confirm else (),
        cross193.schedule(),
        fresh192.openings(),
        fresh192.schedule(fresh192.SCHEDULE),
    ):
        for _, _, b, _ in rows:
            if armies & fresh192.check.layout(b):
                raise ValueError("old army")
    return jobs


def control(job):
    i, swapped, b, f = job
    h, y, a, z = games.verified(b, f, lambda: (rail194.Record(), rail194.Record()))
    for seat in (0, 1):
        if a[seat].changes != z[seat].changes:
            raise ValueError("changed plans")
        army, first, _ = games.orient(b, f, [], seat)
        for change in a[seat].changes:
            relay_trial.check(change, army, first, a[seat].player)
    return {
        "block": i,
        "swapped": swapped,
        "board": b,
        "first": f,
        "events": h,
        "score": y,
    }


def read(source, confirm=False):
    with source.open() as src:
        for job, r in zip(schedule(confirm), map(json.loads, src), strict=True):
            if job != tuple(r[k] for k in ("block", "swapped", "board", "first")):
                raise ValueError("wrong fixture")
            if games.ev.arena.result(r["board"], r["first"], r["events"]) != r["score"]:
                raise ValueError("wrong score")
            yield r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    games.write(a.output, a.workers, control, checked(a.confirm))
