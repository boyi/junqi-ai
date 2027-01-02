"""Scan old controls by public actions, then replay selected games from the start."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from junqi.envs.game import Memory, private_setup
from junqi.search import secured_attack
from scripts import save_trial
from scripts.flag_location_rows import games
from scripts.route_check import verify
from scripts.secured_attack_trial import check_worlds, replay


def controls(inputs):
    for base, changes in inputs:
        for g in save_trial.controls(base, changes, None):
            yield dict(g, key=(g["group"], g["game"], g["side"]))


def screen(g):
    own = private_setup(g["board"], 0)
    m = Memory(own, 0, g["first"])
    times = []
    entry = None
    known = False
    tried = 0
    for k, e in enumerate(g["events"]):
        if not e[0] and (known or -12 in m.board):
            v = m.decision()
            spent = []
            start = perf_counter()
            p = secured_attack.start(v, tuple(e[1:3]), usage=spent)
            times.append(perf_counter() - start)
            tried += bool(spent)
            if p:
                entry = k
                break
        if not e[0] and e[2] in (1, 3):
            known = True
        m.push(e)
    return entry, tried, times


def run(g):
    b, f = g["board"], g["first"]
    versions = []
    for change in (False, True):
        direct, flipped = (replay(b, f, [], seat, change) for seat in (0, 1))
        if direct != flipped:
            raise ValueError("different full games or plans")
        versions.append(direct)
    (old, y, base), (h, z, hit) = versions
    row = {"key": g["key"], "before": y, "after": z, "lengths": [len(old), len(h)]}
    if not hit or hit == base:
        if old != h:
            raise ValueError("unexplained change")
        return row
    t, p = hit
    if old[:t] != h[:t] or z != 1 or len(h) - t > 2 * p.depth - 1:
        raise ValueError("failed conversion")
    check_worlds(b, f, h[:t], p)
    return dict(
        row,
        ply=t,
        old=old[t][1:3],
        new=h[t][1:3],
        depth=p.depth,
        counts=dict(verify(p)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "cases", type=Path, help="second 189 batch, for the diagnostic replay"
    )
    parser.add_argument("--batch", action="append", nargs=2, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    counts = Counter()
    times = []
    jobs = []
    for g in controls(a.batch):
        hit, tried, durations = screen(g)
        times.extend(durations)
        counts.update(games=1, positions=len(durations), attempts=tried)
        if hit is not None:
            counts["hits"] += 1
            jobs.append(g)
    times.sort()
    print(
        counts, [times[int(len(times) * p)] for p in (0.5, 0.95)], times[-1], flush=True
    )
    with a.cases.open() as src:
        (r,) = [
            r
            for r in map(json.loads, src)
            if r["key"] == ["varied", "bomb", 132, 0, 0] and not r["flip"]
        ]
    jobs.append(dict(r, first=r["key"][3]))
    games.write(a.output, a.workers, run, jobs)
