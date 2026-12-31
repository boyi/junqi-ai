"""Exploratory, after reading scores. Limit the number of plans, never a response."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts import escape_eval as trial


class Limited(trial.Player):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def step(self, own, seat, first, h, pending=None):
        if self.due is None and len(self.plans) >= self.limit:
            return self.raw.step(own, seat, first, h, pending)
        return super().step(own, seat, first, h, pending)


@torch.no_grad()
def evaluate(item):
    i, r, row, n = item
    b, first = r["board"], r["first"]
    cut = row["plans"][n]["at"]
    start = row["plans"][0]["at"]
    wide = r["events"][:start] + row["suffix"]
    both = []
    for seat in (0, 1):
        actor = Limited(n)
        line, score = trial.arena.play(actor, b, first, seat)
        if (
            score != trial.arena.result(b, first, line)
            or [trial.describe(p)["at"] for p in actor.plans]
            != [q["at"] for q in row["plans"][:n]]
            or line[:cut] != wide[:cut]
            or line[cut][1:3] != row["plans"][n]["old"]
        ):
            raise ValueError("different prefix or next move")
        both.append((line, score, actor.plans, actor.follow))
    if both[0] != both[1]:
        raise ValueError("seat changed continuation")
    line, score, *_ = both[0]
    return {
        "game": i,
        "plans": n,
        "revert": cut + 1,
        "score": score,
        "end": len(line),
        "last": line[-1],
    }


def run(source, wide, workers, games):
    trial.arena.search.setup()
    items = []
    for i, (r, q) in enumerate(
        zip(trial.report.feed(source), trial.report.feed(wide), strict=True), 1
    ):
        if q["game"] != i or r["score"] != q["base"]:
            raise ValueError("different games")
        if i in games:
            items.extend((i, r, q, n) for n in range(1, len(q["plans"])))
    if set(games) != {i for i, *_ in items}:
        raise ValueError("select games with multiple interventions")
    with ProcessPoolExecutor(workers, initializer=trial.arena.search.setup) as pool:
        for row in pool.map(evaluate, items):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("wide", type=Path)
    p.add_argument("games", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
