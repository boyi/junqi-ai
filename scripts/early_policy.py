"""Verify the historical sampling policy with the original critic and no public head."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, early
from junqi.search import opening_vote as vote
from scripts import early_predict as forecast
from scripts import reexposure_games as games


def jobs(group, predictions):
    with predictions.open() as stream:
        for (key, b), p in zip(
            forecast.trial.jobs((group,)), map(json.loads, stream), strict=True
        ):
            if tuple(p["key"]) != key:
                raise ValueError("different schedule")
            if p["reason"] == "offer":
                yield private_setup(b, 0), p


@torch.no_grad()
def run(job, *, path):
    own, p = job
    models, bank = forecast.assets(path)
    if tuple(p.get("steps", forecast.fit.STEPS)) != models[0].steps:
        raise ValueError("wrong horizon")
    base = games.ev.web.player
    f = p["key"][-1]
    h = p["prefix"]
    v = reconstruct(own, 0, f, h)
    moves = tuple(tuple(p["offer"][k]) for k in ("leader", "revision"))
    a = early.forecast(base, None, bank, v, moves)
    b = early.forecast(base, models, bank, v, moves)
    if a.original != tuple(map(tuple, p["empirical"]["old"])) or b.public != tuple(
        map(tuple, p["empirical"]["public"])
    ):
        raise ValueError("optimized draws changed estimates")
    use = moves[int(vote.prefer(a.original))]
    inputs = list(forecast.match.test_views(v, f, h))
    if len(inputs) != 2:
        raise ValueError("missing seat")
    forecast.match.verify_choice(
        early.Player(base, None, bank), inputs, None, (use, advance140.State())
    )
    return {"key": p["key"], "bank": use, "archived": a.archived}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("group", choices=("172", "173"))
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    games.write(
        a.output, a.workers, partial(run, path=a.model), jobs(a.group, a.predictions)
    )
