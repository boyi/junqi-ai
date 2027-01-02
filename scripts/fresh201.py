"""Generate fixed 191 controls, replay them from the other seat and bind their order."""

import argparse
import json
from pathlib import Path
from random import Random

from junqi.envs.game import deal
from scripts import fresh199, paired200, scenario199
from scripts.fresh198 import STYLES, fresh192, games

SEED = 4501201


def schedule():
    rng = Random(SEED)
    rows = []
    seen = set()
    for i, left in enumerate(STYLES):
        for j, right in enumerate(STYLES):
            b = deal(rng, "test", left, right)
            seen.update(fresh192.check.layout(b))
            for f in (0, 1):
                rows.append((i * len(STYLES) + j, (left, right), b, f))
    if len(rows) != 72 or len(seen) != 72:
        raise ValueError("duplicate formation")
    fresh199.check(seen)
    for _, _, b, _ in fresh199.openings():
        if seen & fresh192.check.layout(b):
            raise ValueError("used by 199")
    for split in scenario199.SPLITS:
        for _, _, a, b, _ in scenario199.schedule(split):
            if any(seen & fresh192.check.layout(t) for t in (a, b)):
                raise ValueError("scenario from 199")
    for _, b in paired200.schedule():
        if seen & fresh192.check.layout(b):
            raise ValueError("used by 200")
    return rows


def read(path):
    with path.open() as src:
        for job, row in zip(schedule(), map(json.loads, src), strict=True):
            i, styles, b, f = job
            if (i, list(styles), b, f) != (
                row["block"],
                row["styles"],
                row["board"],
                row["first"],
            ) or games.ev.arena.result(b, f, row["events"]) != row["score"]:
                raise ValueError("wrong opening or outcome")
            yield job, row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, fresh199.run, schedule())
    print("verified", sum(1 for _ in read(a.output)))
