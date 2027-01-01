"""Compare three rollout policies to the very same full 140 continuations."""

import argparse
import json
from collections import Counter
from functools import lru_cache, partial
from pathlib import Path

import torch

from scripts import early_predict, tempo_fit, tempo_predict
from scripts import rail_forecast as case
from scripts import reexposure_games as games


@lru_cache(maxsize=1)
def methods(path):
    return {
        "long": None,
        "always": tempo_predict.Always(),
        "distill": tempo_fit.load(path),
    }


def jobs(base, bank, path):
    for items in zip(
        *(case.sample(base, bank, policy=p) for p in methods(path).values()),
        strict=True,
    ):
        if any(job[:-1] != items[0][:-1] for job in items):
            raise ValueError("different draws or alternatives")
        yield items


@torch.no_grad()
def run(items, *, path):
    base = games.ev.web.player
    h = case.verified(base, items[0][3], items[0][4])
    return {
        name: case.assess(base, job, h, p)
        for (name, p), job in zip(methods(path).items(), items, strict=True)
    }


def report(rows):
    for name in rows[0]:
        part = [r[name] for r in rows]
        print(name, Counter((r["fast"] == 2, r["full"] == 2) for r in part))
        case.report(part)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("value", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.ev.web.setup()
    _, bank = early_predict.assets(a.value)
    schedule = list(jobs(games.ev.web.player, bank, a.model))
    games.write(a.output, a.workers, partial(run, path=a.model), schedule)
    with a.output.open() as stream:
        report(list(map(json.loads, stream)))
