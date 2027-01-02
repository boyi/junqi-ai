"""Independent earlier controls against the frozen 061 search opponent."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import reconstruct, rotate
from scripts import column_games
from scripts import mine_guard_profile as profile
from scripts import mine_guard_trial as trial
from scripts.check_draws import choose
from scripts.replan_eval import summary


class Rival:
    def step(self, own, seat, first, h, pending=None):
        v = reconstruct(own, seat, first, h)
        move = choose(trial.games.ev.web.player.actor, v)
        return rotate(move, seat), None


def source(paths):
    yield from column_games.source(paths[:7], False)
    for group, path in zip(
        ("156", "158", "159", "160", "161", "162"), paths[7:], strict=True
    ):
        yield from column_games.source([path], True, (group,))


@torch.no_grad()
def run(g):
    g = dict(g, side=0)
    signal = profile.profile(g)
    other = Rival()
    result = trial.run(g, opponent=other)
    if result.get("screen") or result.get("proof"):
        b, f = g["board"], g["first"]
        line, y, *_ = trial.games.verified(
            b, f, lambda: (trial.games.ev.web.player, other)
        )
        if line != g["events"] or y != g["score"]:
            raise ValueError("different opponent or control")
    return dict(result, signal=signal)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    trial.games.write(a.output, a.workers, run, source(a.paths))
    with a.output.open() as stream:
        rows = list(map(json.loads, stream))
    profile.report([r["signal"] for r in rows])
    trial.report(rows)
    print(summary([r["score"] for r in rows], [r["base"] for r in rows], 4))
