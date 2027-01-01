"""Predict public response coordinates using only the observer's information."""

import argparse
import json
from collections import Counter
from math import fsum, log
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import Memory, private_setup
from junqi.search import observed_reply as obs
from scripts import reexposure_games as games
from scripts import tempo_fit


def score(p, m):
    if abs(fsum(p.values()) - 1) > 1e-5 or any(q < 0 for q in p.values()):
        raise ValueError("invalid probability")
    hit = min(p, key=lambda a: (-p[a], a)) == m
    prob = p.get(m, 0.0)
    return {
        "hit": int(hit),
        "mass": prob,
        "nll": -log(max(1e-9, prob)),
        "brier": 1 - 2 * prob + fsum(q * q for q in p.values()),
    }


def tally(base, policy, own, f, h, *, stop=33):
    mem = Memory(own, 0, f)
    weights = obs.initial()
    total = Counter(games=1)
    proposals = None
    for k, event in enumerate(h[:stop]):
        if mem.turn == 0:
            if k + 1 < min(stop, len(h)):
                proposals = obs.predict(base, policy, mem.decision(), event)
        elif k:
            total["turns"] += 1
            if proposals is None:
                total["unavailable"] += 1
            else:
                forecasts = dict(
                    proposals,
                    fixed=obs.mixture(obs.initial(), proposals),
                    adaptive=obs.mixture(weights, proposals),
                )
                # Read the actual response only after every distribution is fixed.
                m = tuple(event[1:3])
                total["covered"] += m in proposals["uniform"]
                for name, p in forecasts.items():
                    total.update(
                        {name + "_" + key: x for key, x in score(p, m).items()}
                    )
                weights = obs.update(weights, proposals, m)
        mem.push(event)
    return total


def run(base, policy, rows):
    totals = Counter()
    for b, f, h in rows:
        totals.update(tally(base, policy, private_setup(b, 0), f, h))
    n = totals["turns"] - totals["unavailable"]
    return {
        k: round(v / n, 6) if n and k.endswith(("_brier", "_nll", "_mass")) else v
        for k, v in totals.items()
    }


def controls(path):
    # The first sixteen whole groups, including both choices of first player.
    for i, g in enumerate(games.stream(path)):
        if g["group"] not in ("172", "173", "175"):
            raise ValueError("wrong cohort")
        if i < 64:
            yield g["board"], g["first"], g["events"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--volunteers114", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    model = tempo_fit.load(a.model)
    if a.volunteers114:
        from scripts.reexposure_audit import human

        rows = human(a.path)
    else:
        rows = controls(a.path)
    print(json.dumps(run(base, model, rows), sort_keys=True))
