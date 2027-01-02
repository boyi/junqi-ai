"""Post-hoc robustness of two opposite changes. Keep only the private prefix."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.models.flag_signal import draws
from junqi.search import bomb_exit
from scripts import exit195, open195, rail194
from scripts.branch_audit import unchanged
from scripts.fresh192 import games
from scripts.save_worlds import Prefix

CASES = {12: 59, 26: 27}


def jobs(controls, n):
    for i, r in enumerate(open195.read(controls), 1):
        if i not in CASES:
            continue
        k = CASES[i]
        f, h = r["first"], r["events"][:k]
        v = reconstruct(private_setup(r["board"], 0), 0, f, h)
        old = tuple(r["events"][k][1:3])
        new = bomb_exit.propose(v, old)
        boards = list(draws(v, n, 19511))
        if not new or n < 1 or len(set(map(tuple, boards))) != n:
            raise ValueError("missing proposal or distinct draws")
        for j, b in enumerate(boards):
            list(unchanged(v, b, f, h))
            yield i, j, b, f, h, old, new


def play(job):
    i, j, b, f, h, old, new = job
    out = {"game": i, "draw": j}
    for key, make, m in (("old", rail194.Record, old), ("exit", exit195.Record, new)):

        def factory(make=make):
            return Prefix(make(), h, 0), Prefix(rail194.Record(), h, 1)

        line, y, *_ = games.verified(b, f, factory)
        if line[: len(h)] != h or tuple(line[len(h)][1:3]) != m:
            raise ValueError("proposal changed")
        if key == "exit" and not y and len(line) <= len(h) + 6:
            raise ValueError("cover failed")
        out[key] = y
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("controls", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--count", type=int, default=8)
    a = p.parse_args()
    games.write(a.output, a.workers, play, list(jobs(a.controls, a.count)))
