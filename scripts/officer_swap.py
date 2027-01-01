"""Stress the three turnarounds by swapping a mine with a weaker enemy."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from junqi.envs.game import reconstruct
from junqi.search.checked_entry import Checked
from junqi.search.evidence import Evidence, combat
from junqi.search.sampling import Sampler, opening, token_support
from junqi.search.tree import Simulation
from scripts.active_eval import arena, web

ROOTS = Path(__file__).parents[1] / "tests/officer_roots.json"
MOVES = {("137", 62): (47, 46), ("139b", 63): (7, 11), ("144", 31): (9, 8)}


def pairs(v, old):
    e = Evidence(v.history)
    i, j = old
    origin = e.at[j]
    mask = token_support(e)
    sampler = Sampler(e, [[1] * 12] * 25)
    rng = Random(14431)
    seen = set()
    for _ in range(256):
        a = opening(v)
        assignment = sampler.draw(rng, fixed={origin: 11})
        for t, r in assignment.items():
            a[t] = -r
        slots = [
            k
            for k in sorted(assignment)
            if 11 in mask[k]
            and -a[k] in mask[origin]
            and combat(v.board[i], -a[k]) == 1
        ]
        if not slots or tuple(a) in seen:
            continue
        seen.add(tuple(a))
        k = rng.choice(slots)
        b = a.copy()
        b[origin], b[k] = b[k], b[origin]
        for army in (a, b):
            sim = Simulation(army, v.history)
            if sim.game.is_terminal() or sim.decision() != v:
                raise ValueError("changed decision point")
        yield a, b
        if len(seen) == 4:
            return
    raise ValueError("too few comparable swaps")


def jobs():
    for r in json.loads(ROOTS.read_text()):
        key = r["group"], r["game"]
        if key in MOVES:
            v = reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"])
            for n, boards in enumerate(pairs(v, r["old"])):
                for outcome, army in zip((2, 1), boards, strict=True):
                    yield key, r, n, outcome, army


def compare(job):
    key, r, n, outcome, b = job
    h, first = r["events"], r["first"]
    result = []
    for player, move in (
        (web.player, tuple(r["old"])),
        (Checked(web.player), MOVES[key]),
    ):
        a = arena.play(player, b, first, 0, prefix=h)
        if a != arena.play(player, b, first, 1, prefix=h):
            raise ValueError("rotation changed play")
        line, score = a
        if tuple(line[len(h)][1:3]) != move or arena.result(b, first, line) != score:
            raise ValueError("unexpected decision or result")
        if not result and line[len(h)][3] != outcome:
            raise ValueError("incorrect swap")
        result.append(score)
    return *key, n, outcome, *result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=web.setup) as pool:
        for row in pool.map(compare, jobs()):
            print(*row, flush=True)
