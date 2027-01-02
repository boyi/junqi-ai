"""Aggregate how the AI could respond to human captures, at actual prefixes only."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge191
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import reclaim203
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def counts(base, b, f, h):
    totals = Counter(games=1)
    own = private_setup(b, 0)
    for k in range(31, len(h)):
        if h[k][0] != 0 or h[k - 1][3] != 1:
            continue
        v = reconstruct(own, 0, f, h[:k])
        totals["after_capture"] += 1
        table = reclaim203.alternatives(v)
        if not table:
            continue
        best = min(table.values(), key=reclaim203.ORDER.index)
        totals[best] += 1
        # No old 114 state may be passed to 191. Each point is independent.
        old = base.step(own, 0, f, h[:k])
        trial = reclaim203.Player(base)
        new = trial.step(own, 0, f, h[:k])
        a, t, raw = games.orient(b, f, h[:k], 1)
        other = reclaim203.Player(base)
        flipped = other.step(private_setup(a, 1), 1, t, raw)
        if flipped != (rotate(new[0], 1), new[1]) or trial.changed != other.changed:
            raise ValueError("inconsistent response after seat change")
        totals["changed"] += int(trial.changed)
        broad = reclaim203.TakeOnce(base)
        accepted = broad.step(own, 0, f, h[:k])
        swapped = reclaim203.TakeOnce(base)
        if (
            swapped.step(private_setup(a, 1), 1, t, raw)
            != (rotate(accepted[0], 1), accepted[1])
            or broad.changed != swapped.changed
        ):
            raise ValueError("inconsistent trade after seat change")
        totals["broad_changed"] += int(broad.changed)
        for name, m in (
            ("recorded", tuple(h[k][1:3])),
            ("incumbent", old[0]),
            ("trial", new[0]),
            ("broad", accepted[0]),
        ):
            if m not in v.actions:
                raise ValueError("illegal response")
            if m in table:
                totals[name + "_" + table[m]] += 1
            if best == "free" and table.get(m) != "free":
                totals[name + "_missed_free"] += 1
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    engine = challenge191.load()[1].player
    totals = Counter()
    for b, f, h in human(a.source):
        totals.update(counts(engine, b, f, h))
    print(json.dumps(totals, sort_keys=True))
