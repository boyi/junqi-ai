"""Counterfactual labels on recorded boards, never an input to forecasts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from junqi._engine import opportunities

from junqi.envs.game import replay, rotate
from junqi.models.formation import restore_into
from junqi.models.opportunity import RankNet
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.opportunity import forecasts, incumbent, predict
from junqi.training.storage import records
from scripts.opportunity_examples import positions


def initialize(control, full, ablated, quiet=None):
    global base, models
    torch.set_num_threads(1)
    base = load_actor(control).search
    models = [
        restore_into(RankNet(), torch.load(f, map_location="cpu", weights_only=True))
        for f in (full, ablated, quiet)
        if f is not None
    ]


def compare(v):
    e = Evidence(v.history, stable_sampling=True)
    predictions = (
        incumbent(base, v, e),
        predict(v, e, models[0]),
        predict(v, e, models[1], ablate=True),
    )
    if len(models) == 3:
        predictions += (predict(v, e, models[2], omit_captures=True),)
    return [forecasts(v, e, p, v.actions) for p in predictions]


def label(game, t, p, v):
    real = replay(game, t).get_global_state()[0]
    if p:
        real = [-x for x in real[::-1]]
    if [max(-1, x) for x in real] != [max(-1, x) for x in v.board]:
        raise ValueError("wrong perspective")
    return opportunities([real], v.quiet, v.actions)


def batch(item):
    n, game = item
    output = []
    for t, p, v in positions(game):
        forecasts = compare(v)
        actual = label(game, t, p, v)
        played = v.actions.index(rotate(game["events"][t][1:3], p))
        output.append(
            {
                "index": n,
                "game": game["game"],
                "ply": t + 1,
                "seat": p,
                "moves": v.actions,
                "estimates": forecasts,
                "actual": actual,
                "played": played,
            }
        )
    return output


def audit(source, output, control, full, ablated, workers, quiet=None):
    paths = [source] if source.is_file() else sorted(source.glob("*/*.jsonl"))
    if not paths:
        raise ValueError("no games")
    items = (g for path in paths for g in records(path))
    total = 0
    with (
        output.open("x") as f,
        ProcessPoolExecutor(
            workers, initializer=initialize, initargs=(control, full, ablated, quiet)
        ) as pool,
    ):
        for n, rows in enumerate(pool.map(batch, enumerate(items), chunksize=8), 1):
            total += len(rows)
            for row in rows:
                print(json.dumps(row), file=f)
            if n % 256 == 0:
                f.flush()
                print(n, total, flush=True)
        print("done", n, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "output", "control", "full", "ablated"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--quiet", type=Path, help="checkpoint trained without declined captures"
    )
    p.add_argument("--workers", type=int, default=5)
    audit(**vars(p.parse_args()))
