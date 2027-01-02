"""Replay the reserve policy independently and check both paired counterfactuals."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search.reserve204 import Reserve
from scripts import first203, fresh204
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.report202 import interval


class Trace(Reserve):
    record = None

    def step(self, own, seat, first, h, pending=None):
        action, post = super().step(own, seat, first, h, pending)
        if self.trial is not None and self.record is None:
            if rotate(action, seat) != self.trial.chosen:
                raise ValueError("wrong action")
            self.record = self.trial, pending, post
        return action, post


def equivalent(record, b, f, h):
    trial, pending, post = record
    k = trial.ply - 1
    v = reconstruct(private_setup(b, 0), 0, f, h[:k])
    if v.board[trial.offered[0]] != trial.rank:
        raise ValueError("wrong attacking rank")
    for a in draws(v, 2, 20490 + k):
        for args in unchanged(v, a, f, h[:k]):
            test = Trace(player())
            if (
                test.step(*args, pending) != (rotate(trial.chosen, args[1]), post)
                or test.record != record
            ):
                raise ValueError("choice or plan depends on a hidden assignment")


def reference(job, fork):
    key, b, f, h, y = job
    if list(key) != fork["key"]:
        raise ValueError("wrong pairing")
    if "tail" not in fork:
        if fork["score"] != y or "ply" in fork:
            raise ValueError("score without intervention")
        return h
    k = fork["ply"] - 1
    tail = fork["tail"]
    if not 31 <= k < len(h) or not tail or tail[0][1:3] == h[k][1:3]:
        raise ValueError("bad intervention")
    line = h[:k] + tail
    if games.ev.arena.result(b, f, line) != fork["score"]:
        raise ValueError("bad fork score")
    return line


def run(pair):
    job, fork = pair
    key, b, f, h, y = job
    other = reference(job, fork)
    row = {"key": key, "score": y}
    # No public proposal anywhere implies no intervention with plans enabled.
    if other == h and not first203.possible(b, f, h):
        return row
    line, z, xs, ys = games.verified(b, f, lambda: (Trace(player()), player()))
    record = xs[0].record
    if record != ys[0].record or xs[0].changed != ys[0].changed:
        raise ValueError("different plan across seats")
    if record is None:
        if line != h or z != y or other != h:
            raise ValueError("changed without a trial")
        return row
    trial = record[0]
    k = trial.ply - 1
    if (
        fork.get("ply") != trial.ply
        or h[k][1:3] != list(trial.old)
        or other[k][1:3] != list(trial.offered)
        or xs[0].changed != (trial.rank != 10)
    ):
        raise ValueError("not the same first opportunity")
    want = (h, y) if trial.rank == 10 else (other, fork["score"])
    if (line, z) != want:
        raise ValueError("replay mismatch")
    equivalent(record, b, f, h)
    return {"key": key, "score": z, "trial": asdict(trial)}


def report(schedule, out):
    counts = Counter()
    scores = []
    with out.open() as src:
        for (job, fork), row in zip(schedule, map(json.loads, src), strict=True):
            key, _, _, _, y = job
            if row["key"] != list(key):
                raise ValueError("wrong order")
            trial = row.get("trial")
            if trial:
                print(key, trial, y, fork["score"], row["score"])
                counts["bomb" if trial["rank"] == 10 else "other"] += 1
            scores.append((y, fork["score"], row["score"]))
    a = np.array(scores)
    print(counts, "191/203/204", a.sum(axis=0))
    for i, j in ((2, 0), (2, 1), (1, 0)):
        d = a[:, i] - a[:, j]
        print(i, j, Counter(d.tolist()), d.sum(), d.mean(), interval(d))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = list(fresh204.read(args.control))
    games.write(args.out, args.workers, run, jobs)
    report(jobs, args.out)
