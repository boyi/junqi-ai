"""Authorized old human records: only aggregate the observed openings on their host."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import private_setup, reconstruct
from junqi.models.early_value import predict
from scripts import early_predict as forecast
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def observed(base, models, bank, own, f, h, y):
    """Compare with logged moves. Never assign this outcome to an unplayed move."""
    if len(h) <= f or h[f][0] != 0:
        raise ValueError("the opening is missing")
    decision = forecast.predict(base, models, bank, own, f, h[:f])
    actual = tuple(h[f][1:3])
    move = decision.get("move", decision["old"])
    c = Counter(
        games=1,
        offers=int("offer" in decision),
        changed=int(move != decision["old"]),
        match=int(actual == move),
        base_match=int(actual == decision["old"]),
    )
    for depth in models[0].steps:
        stop = f + depth
        if len(h) <= stop:
            continue
        v = reconstruct(own, 0, f, h[:stop])
        x = predict(models, [v])[0]
        c[f"n{depth}"] += 1
        c[f"sq{depth}"] += (x - y) ** 2
        c[f"flat{depth}"] += (0.5 - y) ** 2
    return c


@torch.no_grad()
def tally(base, models, bank, rows):
    total = Counter()
    for b, f, h in rows:
        y = games.ev.arena.result(b, f, h)
        for s, name in enumerate(("computer", "human")):
            board, t, events = games.orient(b, f, h, s)
            result = observed(
                base,
                models,
                bank,
                private_setup(board, 0),
                t,
                events,
                1 - y if s else y,
            )
            total.update({name + "_" + k: v for k, v in result.items()})
    return {k: round(v, 6) for k, v in total.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    games.ev.web.player = base
    print(
        json.dumps(
            tally(base, *forecast.assets(a.model), human(a.folder)), sort_keys=True
        )
    )
