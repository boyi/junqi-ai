"""Diagnostic alternatives at a masked decision. No continuation is used to choose a move."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.search import intercept
from junqi.search.rescue import Defence
from scripts import fresh198
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix


def position(path, number, ply):
    i = number - 1
    if i < 0 or ply < 1:
        raise ValueError("expected a positive game number and ply")
    with path.open() as f:
        rows = list(f)
    schedule = list(fresh198.openings())
    if i >= min(len(rows), len(schedule)):
        raise ValueError("missing game")
    row = json.loads(rows[i])
    _, _, b, first = schedule[i]
    line = row["events"]
    if (b, first) != (row["board"], row["first"]) or games.ev.arena.result(
        b, first, line
    ) != row["score"]:
        raise ValueError("wrong control")
    if ply > len(line):
        raise ValueError("missing ply")
    b, first, line = games.orient(b, first, line, line[ply - 1][0])
    return b, first, line[: ply - 1], tuple(line[ply - 1][1:3])


def jobs(pos):
    b, f, h, old = pos
    v = reconstruct(private_setup(b, 0), 0, f, h)
    d = Defence(v)
    for m in v.actions:
        depth = max((n for n in range(1, 4) if intercept.holds(d, [m], n)), default=0)
        yield b, f, h, old, m, depth


def run(job):
    b, f, h, old, m, depth = job
    game = Game(b, f)
    for e in h:
        if game.step(tuple(e[1:3])) != e:
            raise ValueError("bad prefix")
    prefix = h + [game.step(m)]

    # The same first move is forced on both seats, without fabricating any plan.
    def make():
        return Prefix(player(), prefix, 0), Prefix(player(), prefix, 1)

    line, y, *_ = games.verified(b, f, make)
    if line[: len(prefix)] != prefix:
        raise ValueError("different branch")
    return {
        "move": m,
        "old": m == old,
        "depth": depth,
        "score": y,
        "ply": len(line),
        "end": ending(b, f, line),
        "tail": line[len(h) :],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("number", type=int)
    p.add_argument("ply", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, run, jobs(position(a.source, a.number, a.ply)))
    with a.output.open() as src:
        for row in map(json.loads, src):
            print(
                row["move"],
                row["old"],
                row["depth"],
                row["score"],
                row["end"],
                row["ply"],
            )
