"""Conditional fifth-ply continuations. Only the first four public moves are forced."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, paired_reserve, rail_retreat
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged

OWN = [0] * 30 + [
    4,
    6,
    3,
    1,
    4,
    5,
    0,
    3,
    0,
    10,
    9,
    5,
    0,
    8,
    10,
    6,
    0,
    2,
    0,
    7,
    7,
    1,
    2,
    11,
    3,
    1,
    2,
    11,
    12,
    11,
]
H = [
    [0, 40, 36, 0, -1, -1],
    [1, 29, 34, 1, -1, -1],
    [0, 39, 34, 3, -1, -1],
    [1, 24, 39, 0, -1, -1],
]
MOVES = ((44, 39), (49, 48))


def trace(board, first, line, start, bomb):
    """Referee only. Track the original rear officer even after it moves."""
    env = Game(board, first)
    rear = bomb + 5
    result = {}
    for k, e in enumerate(line):
        s, i, j, c, *_ = e
        if k >= start:
            b = env.get_global_state()[0]
            if k == start:
                if b[bomb] != 10 or b.count(10) != 1 or b[rear] not in (7, 8, 9):
                    raise ValueError("wrong fork")
                result["rank"] = b[rear]
            a, t = (j, i) if s else (i, j)
            if b[a] == 10 and c == 3:
                result.update(bomb=k + 1, active=not s, trade=-b[t])
            if a == rear:
                if c == 3 or c == (1 if s else 2):
                    result["lost"] = k + 1
                    rear = None
                elif not s:
                    rear = j
        if env.step((i, j)) != e:
            raise ValueError("wrong replay")
    if not result:
        raise ValueError("missing fork")
    return result


class Prefix:
    def __init__(self, base):
        self.base = base

    def step(self, own, seat, first, h, pending=None):
        if len(h) < len(H):
            turn, i, j, *_ = H[len(h)]
            return rotate((i, j), seat ^ turn), None
        return self.base.step(own, seat, first, h, pending)


@torch.no_grad()
def play(job):
    index, b, option = job
    base = games.ev.web.player
    player = rail_retreat.Player(base) if option else base
    line, y, *_ = games.verified(b, 0, lambda: (Prefix(player), Prefix(base)))
    if line[:4] != H or line[4][:3] != [0, *MOVES[option]]:
        raise ValueError("different conditional decision")
    return {
        "index": index,
        "option": option,
        "score": y,
        "detail": trace(b, 0, line, 4, 44),
        "next": line[5:9],
    }


@torch.no_grad()
def prepare(base, seed):
    v = reconstruct(OWN, 0, 0, H)
    for player, m in zip((base, rail_retreat.Player(base)), MOVES, strict=True):
        if player.step(OWN, 0, 0, H) != (m, advance140.State()):
            raise ValueError("unexpected recommendation or plan")
    worlds = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=seed)
    if len(worlds) != 12 or len(set(map(tuple, worlds))) != 12:
        raise ValueError("need twelve distinct worlds")
    for b in worlds:
        if len(list(unchanged(v, b, 0, H))) != 2:
            raise ValueError("missing seat")
    return [(i, b, k) for i, b in enumerate(worlds) for k in range(2)]


def metrics(items):
    totals = Counter()
    for d, k in items:
        if d.get("bomb", float("inf")) <= k + 8:
            totals["active" if d["active"] else "passive"] += 1
            totals["low"] += d["trade"] <= 6
        else:
            totals["retained"] += 1
        totals["lost"] += d.get("lost", float("inf")) <= k + 8
    return dict(totals)


def report(rows):
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    if (
        not pairs
        or len({a["index"] for a, b in pairs}) != len(pairs)
        or any(
            a["index"] != b["index"] or (a["option"], b["option"]) != (0, 1)
            for a, b in pairs
        )
    ):
        raise ValueError("missing or mismatched army")
    for k in (0, 1):
        sub = [pair[k] for pair in pairs]
        print(
            k, Counter(r["score"] for r in sub), metrics((r["detail"], 4) for r in sub)
        )
    print("paired", Counter(b["score"] - a["score"] for a, b in pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=17405)
    args = p.parse_args()
    games.ev.web.setup()
    jobs = prepare(games.ev.web.player, args.seed)
    games.write(args.output, args.workers, play, jobs)
    with args.output.open() as f:
        rows = list(map(json.loads, f))
    report(rows)
