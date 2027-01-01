"""165 game 131. Was the missed commander a bad decision on similar hidden setups?"""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, forward_camp, paired_reserve
from scripts import rail_case
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged
from scripts.camp_outlook import forecast
from scripts.early_resolve import Start
from scripts.forward_camp import trace

H = [
    [0, 30, 25, 1, -1, -1],
    [1, 16, 21, 0, -1, -1],
    [0, 25, 20, 1, -1, -1],
    [1, 21, 20, 3, -1, -1],
]
MOVES = ((35, 15), (40, 36))


@torch.no_grad()
def prepare(base):
    board = next(b for _, i, b, f in games.jobs(games.CHASE) if i == 131 and not f)
    v = reconstruct(private_setup(board, 0), 0, 0, H)
    print("forecast", forecast(base.actor.search, v, MOVES[0]), flush=True)
    draws = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=17605)
    pool = [board, *draws]
    if len(pool) != 13 or len(set(map(tuple, pool))) != 13:
        raise ValueError("need twelve additional armies")
    for i, b in enumerate(pool):
        inputs = list(unchanged(v, b, 0, H))
        if len(inputs) != 2:
            raise ValueError("missing seat")
        for k, p in enumerate((base, forward_camp.Player(base))):
            match.verify_choice(p, inputs, None, (MOVES[k], advance140.State()))
            yield i, b, k


def run(job):
    i, b, k = job
    m = MOVES[k]

    def players():
        return tuple(Start(games.ev.web.player, H, m) for _ in range(2))

    line, y, *_ = games.verified(b, 0, players)
    if line[:4] != H or line[4][:3] != [0, *m]:
        raise ValueError("different fork")
    return {
        "index": i,
        "option": k,
        "score": y,
        "detail": trace(b, 0, line, 4, 35),
        "next": line[5:9],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.ev.web.setup()
    games.write(a.output, a.workers, run, list(prepare(games.ev.web.player)))
    with a.output.open() as data:
        rows = list(map(json.loads, data))
    print("actual", rows[:2])
    rail_case.report(rows[2:])
