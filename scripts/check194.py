"""Screen old 182 vs 140 games without using results. Replay hits with both policies."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup
from scripts import check193, rail194, relay_trial
from scripts.fresh192 import games


def replay(job):
    i, g = job
    b, f = g["board"], g["first"]
    t = rail194.screen(private_setup(b, 0), f, g["events"])
    row = {"key": [g["group"], g["game"], g["side"]], "archive": t}
    if t is None:
        return row
    h, y, *_ = games.verified(
        b, f, lambda: (relay_trial.Record(False), games.ev.web.player)
    )
    r = {"board": b, "first": f, "events": h, "score": y}
    result = rail194.play((i, r))
    row.update(result)
    if result["entries"]:
        k = result["entries"][0]
        row.update(move=h[k][1:3], length=len(h))
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("inputs", nargs=2, type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, replay, enumerate(check193.source(a.inputs), 1))
