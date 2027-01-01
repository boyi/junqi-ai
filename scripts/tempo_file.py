"""175 game 161. Condition three seventh moves on the same six public events."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, bomb_budget, paired_reserve, pursuit, regroup
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged
from scripts.early_resolve import Start

H = [
    [0, 34, 29, 1, -1, -1],
    [1, 22, 23, 0, -1, -1],
    [0, 29, 28, 1, -1, -1],
    [1, 23, 28, 3, -1, -1],
    [0, 41, 36, 0, -1, -1],
    [1, 16, 21, 0, -1, -1],
]
MOVES = ((39, 24), (44, 38), (44, 48))


@torch.no_grad()
def alternatives(base, own):
    v = reconstruct(own, 0, 0, H)
    old = MOVES[0]
    if base.step(own, 0, 0, H) != (old, advance140.State()):
        raise ValueError("unexpected plan")
    routes = regroup.options(v, old, Guard(v, Evidence(v.history)))
    if not set(MOVES[1:]) <= pursuit.screen(v, old, routes, require_three=True):
        raise ValueError("unsafe camp")
    print("estimate", bomb_budget.before(base.actor.search, v, old))
    draws = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=17516)
    if len(set(map(tuple, draws))) != 12:
        raise ValueError("repeated samples")
    return v, draws


def jobs(base, confirm=False):
    b = next(b for _, i, b, f in games.jobs(games.DISTILL) if i == 161 and f == 0)
    v, draws = alternatives(base, private_setup(b, 0))
    pool = [b, *draws]
    if confirm:
        extra = paired_reserve.sample(
            base.actor, base.base.nets, v, count=32, seed=17517
        )
        if len(set(map(tuple, pool + extra))) != 45:
            raise ValueError("need disjoint samples")
        pool = extra
    for i, board in enumerate(pool):
        if len(list(unchanged(v, board, 0, H))) != 2:
            raise ValueError("missing seat")
        for m in MOVES[:2] if confirm else MOVES:
            yield i, board, m


def run(job):
    i, b, m = job

    def players():
        return tuple(Start(games.ev.web.player, H, m) for _ in range(2))

    h, y, *_ = games.verified(b, 0, players)
    if h[:6] != H or h[6][:3] != [0, *m]:
        raise ValueError("wrong branch")
    return {"id": i, "move": m, "score": y, "reply": h[7]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    games.ev.web.setup()
    games.write(a.output, a.workers, run, list(jobs(games.ev.web.player, a.confirm)))
    with a.output.open() as data:
        rows = list(map(json.loads, data))
    width = 2 if a.confirm else 3
    if not a.confirm:
        print("actual", rows[:width])
        rows = rows[width:]
    for k, m in enumerate(MOVES[:width]):
        part = rows[k::width]
        print(
            m,
            Counter(r["score"] for r in part),
            Counter(
                r["score"] - b["score"]
                for r, b in zip(part, rows[::width], strict=True)
            ),
        )
