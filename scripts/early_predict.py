"""Make predictions directly from dealt openings. Never open the scored game files."""

import argparse
from dataclasses import asdict
from functools import lru_cache, partial
from pathlib import Path
from time import process_time

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, early
from junqi.search import opening_vote as vote
from junqi.search.reflection import action
from scripts import early_fit as fit
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import reflection_games as trial


@lru_cache(maxsize=1)
def assets(path):
    models, bank = fit.load(path)
    expected = {
        tuple(a[:30])
        for _, _, b, _ in games.schedule(fit.COHORTS)
        for a in (b, games.flip(b))
    }
    if set(bank) != expected:
        raise ValueError("not the training pool")
    return models, early.Bank(bank)


def pack(out):
    return {
        "old": out.original,
        "public": out.public,
        "replies": out.replies,
        "archived": out.archived,
    }


@torch.no_grad()
def predict(base, models, bank, own, f, h):
    v = reconstruct(own, 0, f, h)
    old, post = base.step(own, 0, f, h)
    offer, reason = vote.inspect(base, v, old, post)
    result = {"prefix": h, "old": old, "reason": reason, "steps": models[0].steps}
    if not offer:
        return result
    if post != advance140.State():
        raise ValueError("cannot discard a plan")
    moves = offer.leader, offer.revision
    legacy = early.forecast(base, models, None, v, moves, audit=True)
    empirical = early.forecast(base, models, bank, v, moves, audit=True)
    t = process_time()
    choice = early.forecast(base, models, bank, v, moves)
    seconds = process_time() - t
    opposite = early.forecast(
        base, models, bank, vote.mirror(v), tuple(map(action, moves))
    )
    if choice.public != empirical.public or opposite.public != choice.public:
        raise ValueError("different masked valuation")
    use = moves[int(vote.prefer(choice.public))]
    inputs = list(match.test_views(v, f, h))
    if len(inputs) != 2:
        raise ValueError("missing seat")
    match.verify_choice(early.Player(base, models, bank), inputs, None, (use, post))
    return dict(
        result,
        offer=asdict(offer),
        legacy=pack(legacy),
        empirical=pack(empirical),
        move=use,
        seconds=seconds,
    )


def run(job, *, path):
    key, b = job
    base = games.ev.web.player
    f = key[-1]
    h = trial.prefix(base, b, f)
    return dict(key=key, **predict(base, *assets(path), private_setup(b, 0), f, h))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("group", choices=("172", "173"))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, partial(run, path=a.model), trial.jobs((a.group,)))
