"""How much do the two opposing choices tell us about the railway intruder?"""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import bomb_budget, rail_retreat
from junqi.search.evidence import Evidence
from scripts import early_predict
from scripts import rail_case as case
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged


def compatible(halves):
    v = reconstruct(case.OWN, 0, 0, case.H)
    ev = Evidence(v.history)
    for half in sorted(halves):
        if not all(-half[i] in allowed for i, allowed in ev.options.items()):
            continue
        b = [*half, *case.OWN[30:]]
        if len(list(unchanged(v, b, 0, case.H))) != 2:
            raise ValueError("missing seat")
        yield b


def responses(base, b, flipped):
    army, first, h = games.orient(b, 0, case.H, flipped)
    seat = first ^ 1
    own = private_setup(army, seat)
    plan = None
    path = []
    for k in (1, 3):
        m, plan = base.step(own, seat, first, h[:k], plan)
        path.append((rotate(m, flipped), plan))
        if m != tuple(h[k][1:3]):
            break
    return path


@torch.no_grad()
def match(job):
    i, b = job
    base = games.ev.web.player
    path = responses(base, b, 0)
    if path != responses(base, b, 1):
        raise ValueError("changed recommendation or plan")
    hits = sum(m == tuple(case.H[k][1:3]) for (m, _), k in zip(path, (1, 3)))
    return {"index": i, "hits": hits}


class Start:
    """Force only the common opening, then carry plans normally on each side."""

    def __init__(self, base):
        self.base = base

    def step(self, own, seat, first, h, pending=None):
        if not h:
            return rotate(tuple(case.H[0][1:3]), seat), None
        return self.base.step(own, seat, first, h, pending)


@torch.no_grad()
def play(job):
    i, b, option = job
    base = games.ev.web.player
    player = rail_retreat.Player(base) if option else base
    line, y, *_ = games.verified(b, 0, lambda: (Start(player), base))
    if line[:4] != case.H or line[4][:3] != [0, *case.MOVES[option]]:
        raise ValueError("different live continuation")
    return {
        "index": i,
        "option": option,
        "score": y,
        "detail": case.trace(b, 0, line, 4, 44),
    }


def select(pool, rows):
    if [r["index"] for r in rows] != list(range(len(pool))) or any(
        r["hits"] not in (0, 1, 2) for r in rows
    ):
        raise ValueError("incomplete response check")
    for k in range(3):
        group = [r["index"] for r in rows if r["hits"] >= k]
        print(
            k,
            len(group),
            Counter(-pool[i][24] for i in group),
            sum(-pool[i][24] <= 6 for i in group),
            "rear threat",
            sum(7 <= -pool[i][19] <= 10 for i in group),
        )
    picked = Random(17406).sample(group, min(len(group), 12))
    return [(i, pool[i], k) for i in picked for k in (0, 1)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("matches", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.ev.web.setup()
    _, bank = early_predict.assets(a.model)
    pool = list(compatible(bank.openers[None]))
    print(
        "masked",
        bomb_budget.before(
            games.ev.web.player.actor.search,
            reconstruct(case.OWN, 0, 0, case.H),
            case.MOVES[0],
        ),
        flush=True,
    )
    games.write(a.matches, a.workers, match, enumerate(pool))
    with a.matches.open() as data:
        jobs = select(pool, list(map(json.loads, data)))
    print("paired armies", len(jobs) // 2, flush=True)
    games.write(a.trials, a.workers, play, jobs)
    with a.trials.open() as data:
        results = list(map(json.loads, data))
    case.report(results)
