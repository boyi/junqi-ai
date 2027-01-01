"""Compare two fixed moves across new armies compatible with the same prefix."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import paired_reserve
from junqi.search.advance140 import State
from scripts import arbiter_screen, rank_audit, rank_mine
from scripts.branch_audit import unchanged

ev = rank_mine.ev
# Coordinates and prefixes published before sampling. Always attack first.
CASES = {
    ("150", 181): (36, (54, 28), (54, 19)),
    ("147", 5): (62, (49, 19), (49, 24)),
    ("152", 114): (61, (5, 7), (5, 6)),
}


# Selected only after the historical evaluation. Kept out of the puzzle set.
REGRESSIONS = {
    ("149", 87): (44, (51, 50), (39, 38)),
    ("152", 58): (39, (44, 39), (44, 38)),
}


# First non-loss for each game in the earlier sweep. Both moves go to empty squares.
ESCAPE = {("155", 54): (29, (53, 51), (33, 34)), ("155", 113): (36, (37, 38), (30, 34))}


class Forced:
    def __init__(self, t, move):
        self.actor = ev.web.player.actor
        self.t = t
        self.move = move

    def step(self, own, seat, f, h, state):
        if len(h) == self.t:
            return rotate(self.move, seat), State()
        return ev.web.player.step(own, seat, f, h, state)


@torch.no_grad()
def positions(paths, count, cases=CASES):
    base = ev.web.player
    seen = set()
    games = (
        arbiter_screen.source(paths, True)
        if cases == ESCAPE
        else rank_mine.source(paths, "past")
    )
    for g in games:
        k = g["group"], g["game"]
        if k not in cases:
            continue
        t, original, quiet = cases[k]
        own = private_setup(g["board"], 0)
        h, f = g["events"][:t], g["first"]
        v = reconstruct(own, 0, f, h)
        state = rank_audit.pending(base, own, f, h)
        if (
            state != State()
            or base.step(own, 0, f, h, state) != (original, State())
            or quiet not in v.actions
            or v.board[quiet[1]]
        ):
            raise ValueError("unexpected tactical obligation or different case")
        armies = paired_reserve.sample(
            base.actor, base.base.nets, v, count=count, seed=15501
        )
        if len(armies) != count:
            raise ValueError("incomplete batch")
        print("layouts", k, len(set(map(tuple, armies))), flush=True)
        for i, b in enumerate(armies):
            if len(list(unchanged(v, b, f, h))) != 2:
                raise ValueError("different observations")
            yield k, i, b, f, h
        seen.add(k)
    if seen != set(cases):
        raise ValueError("missing case")


@torch.no_grad()
def compare(item):
    k, i, b, f, h = item
    scores = []
    contacts = []
    for m in (CASES | REGRESSIONS | ESCAPE)[k][1:]:
        player = Forced(len(h), m)
        a = ev.arena.play(player, b, f, 0, prefix=h)
        line, y = ev.arena.play(player, b, f, 1, prefix=h)
        if (
            a != (line, y)
            or ev.arena.result(b, f, line) != y
            or line[len(h)][1:3] != list(m)
        ):
            raise ValueError("continuation mismatch")
        contacts.append(line[len(h)][3])
        scores.append(y)
    return {"case": k, "draw": i, "result": contacts[0], "scores": scores}


def run(paths, count, workers, regressions, escape):
    ev.web.setup()
    cases = ESCAPE if escape else REGRESSIONS if regressions else CASES
    tasks = list(positions(paths, count, cases))
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for r in pool.map(compare, tasks):
            print(json.dumps(r), flush=True)
    print("done", len(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--regressions", action="store_true")
    subset.add_argument("--escape", action="store_true")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
