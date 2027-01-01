"""Complete the intervention window for all 140 controls, in both physical seats."""

import argparse
import json
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import private_setup
from scripts import reexposure_games as games

LIMIT = 16


@torch.no_grad()
def prefix(base, b, f):
    env = Game(b, f)
    h = []
    own = [private_setup(b, s) for s in range(2)]
    plans = [None, None]
    while len(h) < LIMIT and not env.is_terminal():
        s = env.current_player()
        m, plans[s] = base.step(own[s], s, f, h, plans[s])
        h.append(env.step(m))
    return h, plans


def run(job):
    name, n, b, f = job
    base = games.ev.web.player
    h, plans = prefix(base, b, f)
    board, first, line = games.orient(b, f, h, 1)
    if prefix(base, board, first) != (line, plans[::-1]):
        raise ValueError("seat changed play or plan")
    return {"group": name, "game": n, "board": b, "first": f, "events": h}


def stream(path):
    with path.open() as data:
        for job, g in zip(games.jobs(games.CAMP), map(json.loads, data), strict=True):
            if (g["group"], g["game"], g["board"], g["first"]) != job:
                raise ValueError("different opening")
            env = Game(g["board"], g["first"])
            for e in g["events"]:
                if env.step(tuple(e[1:3])) != e:
                    raise ValueError("different move")
            if len(g["events"]) > LIMIT or (
                len(g["events"]) < LIMIT and not env.is_terminal()
            ):
                raise ValueError("wrong horizon")
            yield g


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, run, games.jobs(games.CAMP))
    print("verified", sum(1 for _ in stream(a.output)))
