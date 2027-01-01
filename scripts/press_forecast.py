"""Precompute masked paired forecasts. Never give a referee position to rollout()."""

import argparse
from functools import partial
from pathlib import Path

import torch

from junqi.search import front_cover, press, regroup, tempo_cover
from scripts import cost_trial, press_games, tempo_check
from scripts import reexposure_games as games


@torch.no_grad()
def run(job, *, risk):
    g, r = job
    base = games.ev.web.player
    v, m, a, h = press_games.fork(g, r)
    info = {"key": [g[k] for k in cost_trial.KEYS], "t": len(h), "attack": m, "wait": a}
    if not front_cover.offer(base, risk, v, m) or regroup.develop(base, v, m) != a:
        raise ValueError("different offer")
    if not tempo_cover.hazards(v, a):
        info["features"] = press.forecast(base, risk, v, m, a)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=press_games.GROUPS)
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    head = tempo_check.frozen(a.policy)
    games.write(
        a.output,
        a.workers,
        partial(run, risk=head),
        press_games.altered(a.paths, a.split, a.trial),
    )
