"""Freeze 197 and screen both players throughout fresh 191 self-play games."""

import argparse
from functools import lru_cache
from pathlib import Path
from random import Random

from junqi import challenge191
from junqi.envs.game import Memory, deal, private_setup
from junqi.models import gate_return
from junqi.search import gate_trade
from scripts import cross193, fresh192, open195, pairs197
from scripts.pairs197 import games

STYLES = ("random", "reserve", "screen", "fortress", "center", "advanced")


def openings():
    rng = Random(4501198)
    for a, left in enumerate(STYLES):
        for b, right in enumerate(STYLES):
            board = deal(rng, "test", left, right)
            for first in (0, 1):
                yield a * len(STYLES) + b, (left, right), board, first


def check(halves):
    for rows in (
        open195.schedule(True),
        open195.schedule(),
        cross193.schedule(),
        fresh192.openings(),
        fresh192.schedule(fresh192.SCHEDULE),
    ):
        for _, _, b, _ in rows:
            if halves & fresh192.check.layout(b):
                raise ValueError("previously used half")


def schedule():
    rows = list(openings())
    halves = {h for _, _, b, _ in rows for h in fresh192.check.layout(b)}
    if len(halves) != len(rows):
        raise ValueError("duplicate formation")
    check(halves)
    return rows


@lru_cache(maxsize=1)
def player():
    # 191 is stateless. Only a new 197 wrapper may keep a trial for one match.
    return challenge191.load()[1].player


def confirmed(own, f, events):
    mem = Memory(own, 0, f)
    for k, event in enumerate(events):
        p, i, j = event[:3]
        if (
            not p
            and mem.board[j] == -13
            and gate_trade.confirmed(mem.decision(), (i, j))
        ):
            return k
        mem.push(event)


def run(job):
    index, styles, b, f = job
    events, y, *_ = games.verified(b, f, lambda: (player(), player()))
    branches = []
    for seat in (0, 1):
        board, turn, h = games.orient(b, f, events, seat)
        t = confirmed(private_setup(board, 0), turn, h)
        if t is not None:
            key = (index, f, seat)
            row = key, board, turn, h, 1 - y if seat else y, t
            branches.append(
                pairs197.compare(row, player, player, selector=gate_return.identified)
            )
    return {
        "block": index,
        "styles": styles,
        "board": b,
        "first": f,
        "events": events,
        "score": y,
        "branches": branches,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, schedule())
