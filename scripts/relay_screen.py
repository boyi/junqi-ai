"""Scan archived controls for three-turn defeats after a mined flag entry."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.search import mine_guard, relay_guard
from scripts import mine_guard_rival, save_trial


def inspect(g):
    mem = Memory(private_setup(g["board"], 0), 0, g["first"])
    key = [g["group"], g["game"], g["side"]]
    n = 0
    for k, e in enumerate(g["events"]):
        s, i, j, outcome = e[:4]
        if not s and not outcome and -13 in mem.board[45:55]:
            v = mem.decision()
            old = i, j
            d = relay_guard.alarm(v, old)
            if d:
                n += 1
                for m in relay_guard.candidates(d):
                    if m != old and mine_guard.holds(d, m, 3, 30000):
                        return {"key": key, "alarms": n, "ply": k, "old": list(old)}
        mem.push(e)
    return {"key": key, "alarms": n}


def source(paths, rival=False):
    if rival:
        if len(paths) != 13:
            raise ValueError("expected thirteen 061 archives")
        for g in mine_guard_rival.source(paths):
            yield dict(g, side=0)
    else:
        yield from save_trial.archive(paths)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--rival", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    with a.output.open("x") as dst, ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(inspect, source(a.paths, a.rival), chunksize=8):
            print(json.dumps(row), file=dst)
            if "ply" in row:
                print(row, flush=True)
