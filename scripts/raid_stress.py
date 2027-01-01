"""Replay the same two ideas under other compatible opponent lineups."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.search import margin, paired_reserve
from scripts import margin_follow as follow
from scripts import margin_gamescore as score
from scripts import margin_rows as rows
from scripts.branch_audit import unchanged

ev = score.ev
COUNT = 8


def cases():
    path = Path(__file__).resolve().parents[1] / "tests/raid_cost.json"
    for r in json.loads(path.read_text()):
        r["offer"]["own"] = [0] * 30 + r["offer"]["own"]
        yield r


@torch.no_grad()
def replay(job):
    r, draw = job
    base = ev.web.player
    v, q = rows.unpack(r)
    s = r["offer"]
    h, f = s["prefix"], s["first"]
    b = paired_reserve.sample(base.actor, base.base.nets, v, count=COUNT, seed=16004)[
        draw
    ]
    list(unchanged(v, b, f, h))
    result = []
    for player, action in ((base, q.old), (margin.RescuePlayer(base), q.new)):
        line, y = ev.arena.play(player, b, f, 0, prefix=h)
        if (
            tuple(line[len(h)][1:3]) != action
            or ev.arena.play(player, b, f, 1, prefix=h) != (line, y)
            or ev.arena.result(b, f, line) != y
        ):
            raise ValueError("different arm, seat or score")
        tail = line[len(h) :]
        lost = score.lost(v, tail) or follow.two_turns(s, tail)
        result.append([y, lost, len(tail)])
    return [r["group"], r["game"], draw, *result]


def run(output, workers):
    jobs = ((r, n) for r in cases() for n in range(COUNT))
    with (
        output.open("x") as dst,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for i, r in enumerate(pool.map(replay, jobs), 1):
            print(json.dumps(r), file=dst, flush=True)
            if not i % COUNT:
                print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
