"""Compare estimates on frozen, publicly reachable targets. Truth is attached last."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.formation import distribution, restore
from junqi.models.policy import load_actor
from junqi.search.joint import MINES, SHIELD
from junqi.search.posterior import update
from junqi.training.storage import records
from scripts.formation_examples import label, positions


@torch.no_grad()
def forecasts(search, nets, v, ev, cells):
    raw = search.distribution(ev, v.history).tolist()
    old = update(v, ev, raw, search.posterior, require_breach=False)
    estimates = {"raw": [raw[j][10] for j in cells], "old": [old[j][10] for j in cells]}
    for name, net in nets.items():
        q = distribution(net, v, ev)
        estimates[name] = (q @ MINES.double())[cells].tolist()
        # Training samples the four shield sizes uniformly. Reweight the
        # three-mine hypothesis to 50% a priori, common to all opponents.
        p = q * (1 + 2 * SHIELD)
        estimates[name + "_half"] = (p @ MINES.double() / p.sum())[cells].tolist()
    return estimates


def evaluate(search, nets, paths):
    for path in paths:
        for rec in records(path):
            replay(rec)
            for p in (0, 1):
                mem = Memory(private_setup(rec["initial"], p), p, rec["first"])
                for t, v, ev, _, targets in positions(mem, rec["events"]):
                    cells = sorted(targets)
                    result = forecasts(search, nets, v, ev, cells)
                    truth = MINES[label(rec["initial"], p), cells].tolist()
                    yield {
                        "group": path.parent.name,
                        "file": path.name,
                        "game": rec["game"],
                        "p": p,
                        "t": t,
                        "cells": cells,
                        "estimates": result,
                        "truth": truth,
                    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("incumbent", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    nets = {
        k: restore(torch.load(p, map_location="cpu", weights_only=True))
        for k, p in (("static", args.control), ("active", args.model))
    }
    for row in evaluate(load_actor(args.incumbent).search, nets, args.paths):
        print(json.dumps(row, allow_nan=False))
