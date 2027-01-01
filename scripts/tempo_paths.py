"""Post-game only. Compare free rollouts with a common referee and a forced first ply."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi.search.tree import Simulation
from scripts import rail_forecast, tempo_case
from scripts import reexposure_games as games

LIMIT = 16


def active(b, line, stop):
    # Both players' counts in their respective orientations.
    for seat in range(2):
        z, _, h = games.orient(b, 0, line[:stop], seat)
        yield rail_forecast.bombs(z, h, seat)


def tally(b, h, guess):
    if h[0] != guess[0]:
        raise ValueError("wrong forced start")
    c = Counter(games=1)
    for depth in (2, 3, 5, 8, 16):
        c["path" + str(depth)] += h[:depth] == guess[:depth]
    for depth in (8, 16):
        for a, p in zip(active(b, h, depth), active(b, guess, depth), strict=True):
            c["actual" + str(depth)] += a == 2
            c["forecast" + str(depth)] += p == 2
            c["overlap" + str(depth)] += a == p == 2
    return c


@torch.no_grad()
def compare(base, policy, rows):
    sims = []
    for b, h in rows:
        sim = Simulation(b, ())
        sim.move(tuple(h[0][1:3]))
        sims.append(sim)
    for k in range(2, LIMIT + 1):
        rail_forecast.advance(base, k, sims, policy)
    result = Counter()
    for (b, h), s in zip(rows, sims, strict=True):
        result.update(tally(b, h, list(map(list, s.prefix))))
    return result


def batches(path):
    rows = []
    for g in games.stream(path):
        if g["group"] not in ("172", "173", "175"):
            raise ValueError("wrong cohort")
        b, f, h = games.orient(g["board"], g["first"], g["events"], g["first"])
        if f != 0:
            raise ValueError("wrong orientation")
        rows.append((b, h))
        if len(rows) == 64:
            yield rows
            rows = []
    if rows:
        yield rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("control", type=Path)
    a = p.parse_args()
    games.ev.web.setup()
    methods = tempo_case.methods(a.model)
    counts = {name: Counter() for name in methods}
    for rows in batches(a.control):
        for name, policy in methods.items():
            counts[name].update(compare(games.ev.web.player, policy, rows))
    for k, v in counts.items():
        print(k, dict(v))
