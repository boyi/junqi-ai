"""Undo consensus reversals once or repeatedly, retaining both players' plans."""

import argparse
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from junqi import challenge191
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search.root_choice import Player
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.fresh201 import schedule


@lru_cache(maxsize=1)
def candidate():
    return Player(challenge191.load()[1].player)


class Trace:
    def __init__(self, once):
        self.once = once
        self.changes = []
        self.plans = []
        self.inputs = []

    def step(self, own, seat, first, h, pending):
        args = own, seat, first, h, pending
        if self.once and self.changes:
            move, post = player().step(*args)
        else:
            old, (move, post), r = candidate().compare(*args)
            if r is not None:
                if old != player().step(*args):
                    raise ValueError("not the incumbent move")
                self.inputs.append((pending, post))
                self.changes.append(dict(ply=len(h) + 1, **asdict(r)))
        self.plans.append(post)
        return move, post


def verify_hidden(b, f, events, trace):
    own = private_setup(b, 0)
    for row, (pending, post) in zip(trace.changes, trace.inputs, strict=True):
        h = events[: row["ply"] - 1]
        v = reconstruct(own, 0, f, h)
        for army in draws(v, 2, 450201 + len(h)):
            for setup, seat, first, line in unchanged(v, army, f, h):
                old, new, r = candidate().compare(setup, seat, first, line, pending)
                if (
                    r is None
                    or dict(ply=len(h) + 1, **asdict(r)) != row
                    or old != (rotate(row["search"], seat), post)
                    or new != (rotate(row["prior"], seat), post)
                ):
                    raise ValueError("decision changed on a compatible hidden army")


def trial(b, f, once):
    h, score, normal, other = games.verified(b, f, lambda: (Trace(once), player()))
    trace, swap = normal[0], other[0]
    if trace.changes != swap.changes or trace.plans != swap.plans:
        raise ValueError("seat changed plans or root comparisons")
    if not once:
        verify_hidden(b, f, h, trace)
    return {"events": h, "score": score, "changes": trace.changes}


def run(job):
    block, _, b, f = job
    repeated = trial(b, f, False)
    changes = repeated["changes"]
    once = repeated
    if len(changes) > 1:
        once = trial(b, f, True)
        if (
            once["changes"] != changes[:1]
            or once["events"][: changes[1]["ply"] - 1]
            != repeated["events"][: changes[1]["ply"] - 1]
            or once["events"][changes[1]["ply"] - 1][1:3] != list(changes[1]["search"])
        ):
            raise ValueError("unexpected second divergence")
    return {"block": block, "first": f, "once": once, "repeated": repeated}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, schedule())
