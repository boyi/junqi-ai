"""Evaluate masked probabilities on archived games with separate referee labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import replay, rotate
from junqi.models.formation import restore_into
from junqi.models.policy import load_actor
from junqi.models.pursuit import (
    conditions,
    estimate,
    mask,
    network,
    possible,
    probabilities,
)
from junqi.search.evidence import Evidence
from junqi.search.opportunity import incumbent, predict
from junqi.training.storage import records
from scripts.pursuit_examples import labels, positions


def initialize(base, joint, rank, mixed):
    global actor, models
    torch.set_num_threads(1)
    actor = load_actor(base)
    models = [
        restore_into(network(), torch.load(path, map_location="cpu", weights_only=True))
        for path in (rank, joint, mixed)
    ]


def forecasts(v, actions):
    ev = Evidence(v.history, stable_sampling=True)
    rules = [conditions(v, ev, m) for m in actions]
    queries = torch.tensor([mask(q) for q in rules])
    ok = torch.tensor([possible(ev, q) for q in rules])
    rows = [incumbent(actor.search, v, ev), predict(v, ev, actor.search.opportunity)]
    scores = [(estimate(torch.tensor([pred]), queries) * ok).tolist() for pred in rows]
    return scores + [probabilities(net, v, ev, actions) for net in models]


def evaluate(job):
    path, k = job
    group = []
    for row in records(path):
        for t, p, v, actions in positions(row):
            z = forecasts(v, actions)
            real = replay(row, t).get_global_state()[0]
            if p:
                real = [-x for x in real[::-1]]
            y = labels(real, v, actions)
            played = rotate(row["events"][t][1:3], p)
            group.append(
                {
                    "family": path.parent.name,
                    "file": path.name,
                    "board": k * 8 + (row["game"] - 1) // 4,
                    "g": row["game"],
                    "t": t,
                    "p": p,
                    "actions": actions,
                    "played": played,
                    "scores": z,
                    "actual": y,
                }
            )
    return group


def run(source, out, base, joint, rank, mixed, workers):
    files = sorted(source.glob("*/*.jsonl"))
    if not files:
        raise ValueError("missing games")
    with (
        out.open("x") as stream,
        ProcessPoolExecutor(
            workers, initializer=initialize, initargs=(base, joint, rank, mixed)
        ) as pool,
    ):
        for group in pool.map(evaluate, [(path, i) for i, path in enumerate(files)]):
            for event in group:
                print(json.dumps(event), file=stream)
            print(len(group), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "out", "base", "joint", "rank", "mixed"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
