"""Replay every game with a possible public change. No conditioning on enemy ranks."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search.reclaim203 import TakeOnce
from scripts import metrics202, score203
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.report202 import interval


def possible(b, f, h):
    own = private_setup(b, 0)
    for k in range(31, len(h)):
        if h[k][0] or h[k - 1][3] != 1:
            continue
        v = reconstruct(own, 0, f, h[:k])
        if TakeOnce.propose(v, tuple(h[k][1:3])) is not None:
            return True
    return False


class Trace(TakeOnce):
    intervention = None

    def step(self, own, s, f, h, pending=None):
        before = self.changed
        m, post = super().step(own, s, f, h, pending)
        if not before and self.changed:
            self.intervention = (len(h), rotate(m, s), pending, post)
        return m, post


def run(job):
    key, b, f, h, y = job
    if not possible(b, f, h):
        return {"key": key, "score": y}
    line, z, first, other = games.verified(b, f, lambda: (Trace(player()), player()))
    record = first[0].intervention
    # verified() reverses seats when playing but returns both pairs in factory order.
    if record != other[0].intervention:
        raise ValueError("different choice or plan after seat change")
    if record is None:
        if line != h or z != y:
            raise ValueError("different reference")
        return {"key": key, "score": y}
    k, m, pending, post = record
    if line[:k] != h[:k] or h[k][1:3] == list(m):
        raise ValueError("wrong first difference")
    v = reconstruct(private_setup(b, 0), 0, f, h[:k])
    for a in draws(v, 2, 20390 + k):
        for args in unchanged(v, a, f, h[:k]):
            fresh = Trace(player())
            if (
                fresh.step(*args, pending) != (rotate(m, args[1]), post)
                or fresh.intervention != record
            ):
                raise ValueError("different decision at an identical information set")
    return {"key": key, "score": z, "ply": k + 1, "tail": line[k:]}


def jobs(source, prior):
    controls = metrics202.controls if prior else score203.controls
    for n, b, f, r in controls(source):
        for s in (0, 1):
            yield (
                (n + 1, f, s),
                *games.orient(b, f, r["events"], s),
                1 - r["score"] if s else r["score"],
            )


def report(schedule, out):
    delta = []
    changes = 0
    with out.open() as src:
        for (key, b, f, h, y), r in zip(schedule, map(json.loads, src), strict=True):
            if r["key"] != list(key):
                raise ValueError("wrong pairing")
            z = r["score"]
            if "tail" in r:
                k = r["ply"] - 1
                if games.ev.arena.result(b, f, h[:k] + r["tail"]) != z:
                    raise ValueError("incorrect score")
                print(key, k + 1, h[k][:4], r["tail"][0][:4], y, z)
                changes += 1
            elif z != y:
                raise ValueError("changed score with no change")
            delta.append(z - y)
    print(changes, sum(delta), np.mean(delta), interval(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prior", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    schedule = list(jobs(a.control, a.prior))
    games.write(a.out, a.workers, run, schedule)
    report(schedule, a.out)
