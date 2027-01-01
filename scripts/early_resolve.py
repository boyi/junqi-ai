"""172 game 26. Replay both orders and both replies on the same unseen armies."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, paired_reserve
from scripts import early_order
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged

# Only the decision maker's formation and publicly revealed events.
OWN = [0] * 30 + [
    9,
    1,
    8,
    1,
    7,
    10,
    0,
    2,
    0,
    1,
    2,
    4,
    0,
    6,
    10,
    5,
    0,
    6,
    0,
    3,
    7,
    2,
    4,
    11,
    3,
    5,
    3,
    11,
    12,
    11,
]
LEFT = [
    [0, 30, 25, 1, -1, -1],
    [1, 16, 21, 0, -1, -1],
    [0, 25, 26, 1, -1, -1],
    [1, 21, 26, 3, 58, 3],
]
RIGHT = [[0, 34, 29, 1, -1, -1], [1, 24, 29, 3, -1, -1]]
ORDERS = (LEFT + RIGHT, RIGHT + LEFT)
MOVES = ((35, 25), (32, 27))


class Start:
    """Conditional continuation only. No plans inferred for the forced part."""

    def __init__(self, base, h, m):
        self.base, self.h, self.m = base, h, m

    def step(self, own, s, f, h, pending=None):
        if len(h) < len(self.h):
            turn, i, j, *_ = self.h[len(h)]
            return rotate((i, j), s ^ turn), None
        if len(h) == len(self.h):
            return rotate(self.m, s), None
        return self.base.step(own, s, f, h, pending)


@torch.no_grad()
def play(job):
    index, board, order, move = job
    base = games.ev.web.player
    h, m = ORDERS[order], MOVES[move]

    def pair():
        return (Start(base, h, m), Start(base, h, m))

    line, y, *_ = games.verified(board, 0, pair)
    if line[: len(h)] != h or line[len(h)][:3] != [0, *m]:
        raise ValueError("different conditional start")
    return {
        "id": index,
        "order": order,
        "move": move,
        "score": y,
        "next": line[len(h) + 1 : len(h) + 5],
        "length": len(line),
    }


def jobs(worlds):
    for i, b in enumerate(worlds):
        for j in range(2):
            v = reconstruct(OWN, 0, 0, ORDERS[j])
            if len(list(unchanged(v, b, 0, ORDERS[j]))) != 2:
                raise ValueError("need compatible armies in both seats")
            for k in range(2):
                yield i, b, j, k


@torch.no_grad()
def prepare(base):
    draws = []
    probes = []
    for j, h in enumerate(ORDERS):
        args = (OWN, 0, 0, h)
        v = reconstruct(*args)
        old, post = base.step(*args)
        if old != MOVES[j] or post != advance140.State():
            raise ValueError("not the expected uncommitted recommendation")
        draws.append(
            paired_reserve.sample(base.actor, base.base.nets, v, seed=17326, count=6)
        )
        probes.append(
            [
                early_order.probe(
                    base, args, None, v, f"order-{i}".encode(), ("tree", "balanced")
                )[0]
                for i in range(16)
            ]
        )
    worlds = [b for pair in zip(*draws, strict=True) for b in pair]
    if len(set(map(tuple, worlds))) != 12:
        raise ValueError("duplicate armies")
    print(
        "shared keys",
        *[dict(Counter(x)) for x in probes],
        sum(x == y for x, y in zip(*probes, strict=True)),
        flush=True,
    )
    return worlds


def report(rows):
    scores = {(r["id"], r["order"], r["move"]): r["score"] for r in rows}
    if len(rows) != 48 or len(scores) != 48:
        raise ValueError("incomplete schedule")
    for j in range(2):
        pairs = [(scores[i, j, 0], scores[i, j, 1]) for i in range(12)]
        print(
            j,
            list(map(sum, zip(*pairs))),
            sum(a > b for a, b in pairs),
            sum(a < b for a, b in pairs),
        )
    for k in range(2):
        print(
            "order changed score",
            k,
            sum(scores[i, 0, k] != scores[i, 1, k] for i in range(12)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    games.ev.web.setup()
    worlds = prepare(games.ev.web.player)
    games.write(args.output, args.workers, play, jobs(worlds))
    with args.output.open() as data:
        report(list(map(json.loads, data)))
