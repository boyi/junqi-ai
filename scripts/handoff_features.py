"""Forecast every opportunity without consulting the battle or terminal labels."""

import argparse
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.search import handoff as policy
from junqi.search import handoff_forecast as forecast
from scripts import handoff_trial as trial
from scripts import reexposure_games as games


def offers(own, f, h):
    mem = Memory(own, 0, f)
    for t, e in enumerate(h):
        s, x, j = e[:3]
        if not s and policy.eligible(mem.board, mem.moved, (x, j)):
            v = mem.decision()
            if q := policy.offer(v, (x, j)):
                yield t, v, q
        mem.push(e)


def jobs(paths):
    for g in trial.source(paths):
        own = private_setup(g["board"], 0)
        for t, v, q in offers(own, g["first"], g["events"]):
            yield (g["group"], g["game"], g["side"], t), v, q


def run(job):
    key, v, q = job
    features = forecast.forecast(games.ev.web.player, v, q)
    return {"key": key, "old": q.old, "move": q.move, "features": features}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, run, jobs(a.paths))
