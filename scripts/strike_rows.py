"""Compute inputs before the referee labels the hidden targets. Offline only."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models import strike
from scripts import lineup_fit
from scripts import reexposure_games as games
from scripts.return_eval import SCHEDULE

SPLITS = {
    "train": lineup_fit.TRAIN,
    "past": (*lineup_fit.PAST, *games.LINEUP),
    "fresh": games.STRIKE,
}


def source(paths, split):
    for name, path in zip(SPLITS[split], paths, strict=True):
        for g in games.stream(path):
            if g["group"] != name:
                raise ValueError("wrong cohort")
            yield g


def scan(g):
    b, f, h = g["board"], g["first"], g["events"]
    env = Game(b, f)
    memories = [Memory(private_setup(b, s), s, f) for s in range(2)]
    rows = []
    for k, e in enumerate(h[: strike.LIMIT]):
        s, a, d, *_ = e
        mem = memories[s]
        if mem.board[a] == 10 and mem.board[d] == -13:
            v = mem.decision()
            m = rotate((a, d), s)
            inputs = strike.targets(games.ev.web.player.actor.search, v, m)
            for j, (x, p) in inputs.items():
                r = abs(env.get_global_state()[0][rotate((0, j), s)[1]])
                if not p[r - 1]:
                    raise ValueError("impossible referee label")
                rows.append(
                    {"side": s, "ply": k, "move": m, "j": j, "x": x, "p": p, "rank": r}
                )
        if env.step((a, d)) != e:
            raise ValueError("different public history")
        for memory in memories:
            memory.push(e)
    return {"group": g["group"], "game": g["game"], "rows": rows}


def read(path, split):
    with path.open() as data:
        schedule = (
            (name, n)
            for name in SPLITS[split]
            for n in range(1, 4 * SCHEDULE[name][1] + 1)
        )
        for g, (name, n) in zip(map(json.loads, data), schedule, strict=True):
            if (g["group"], g["game"]) != (name, n):
                raise ValueError("incorrect group or order")
            for row in g["rows"]:
                yield dict(row, group=name, game=n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=SPLITS)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, scan, source(a.paths, a.split))
