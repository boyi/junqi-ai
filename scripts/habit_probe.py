"""Prequential scoring: forecast first, reveal labels for scoring, then update from play."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.formation import distribution
from junqi.models.policy import load_actor
from junqi.search.habits import Habit, forecast
from junqi.search.joint import MINES, SHIELD
from junqi.training.storage import records
from scripts.formation_examples import label, positions
from scripts.habit_series import learn


def predictions(base, net, v, ev, habit, cells):
    ref = distribution(base, v, ev) * (1 + 2 * SHIELD)
    q = (ref / ref.sum(), forecast(net, v, ev, Habit()), forecast(net, v, ev, habit))
    return [(p @ MINES.double())[cells].tolist() for p in q]


def probe(base, search, rows, *, archive=False):
    """Each track encounters a given board once. No passing state between tracks."""
    if len(rows) != 32:
        raise ValueError("expected 8 rounds of four isolated tracks")
    states = {(lane, who): Habit() for lane in range(4) for who in ("new", "old")}
    for n, r in enumerate(rows):
        replay(r)
        j, seat = divmod(n, 4)
        lane = seat ^ (j % 4)
        if r["players"].index("new") != seat // 2 or r["first"] != seat % 2:
            raise ValueError("wrong rotation")
        for side, who in enumerate(r["players"]):
            search.habit = states[lane, who]
            if (
                who == "new"
                and not archive
                and (r["lane"] != lane or abs(r["prior"] - search.habit.rate) > 1e-6)
            ):
                raise ValueError("unreproducible history")
            mem = Memory(private_setup(r["initial"], side), side, r["first"])
            samples = []
            for t, v, ev, _, targets in positions(mem, r["events"]):
                cells = sorted(targets)
                estimates = predictions(
                    base, search.formation, v, ev, search.habit, cells
                )
                samples.append({"t": t, "cells": cells, "predictions": estimates})
            # The scorer alone uses the flag and mine label. Learning uses
            # only the public transcript and the observer's private setup.
            truth = label(r["initial"], side)
            for sample in samples:
                sample["truth"] = MINES[truth, sample["cells"]].tolist()
            after = learn(search, r, side)
            if who == "new" and not archive and abs(r["next"] - after.rate) > 1e-6:
                raise ValueError("unreproducible update")
            yield {
                "game": n + 1,
                "lane": lane,
                "observer": who,
                "turn": j,
                "prior": search.habit.rate,
                "intact": int(SHIELD[truth]),
                "samples": samples,
                "after": after.rate,
            }
            states[lane, who] = after


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--archive", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    baseline = load_actor(args.base).search.formation
    search = load_actor(args.model).search
    for f in args.paths:
        data = list(records(f))
        for x in probe(baseline, search, data, archive=args.archive):
            print(json.dumps(dict(group=f.parent.name, file=f.name, **x)), flush=True)
