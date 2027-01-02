"""Measure one relocation per perspective; score acceptance rules on identical forks."""

import argparse
from dataclasses import asdict
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import rotate
from junqi.models.flag_signal import draws
from junqi.search.officer_contact import Player
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.fresh202 import branch, openings


class Observer:
    def __init__(self, policy=Player):
        self.policy = policy(player(), lambda option: False)
        self.plans = {}

    def step(self, own, s, f, h, pending):
        m, post = self.policy.step(own, s, f, h, pending)
        self.plans[len(h)] = post
        return m, post


def verify(trial, f, h, factory=Player):
    new, plan = trial.alternate()
    for b in draws(trial.v, 2, 20222 + len(h)):
        for own, s, first, raw in unchanged(trial.v, b, f, h):
            policy = factory(player(), lambda option: True)
            decision = policy.step(own, s, first, raw, trial.pending)
            if policy.trial != trial or decision != (rotate(new, s), plan):
                raise ValueError("changed intervention, features or plan")


def resume(b, f, line, trace, other):
    trial = trace.policy.trial
    if trial is None:
        return None
    k = len(trial.v.history)
    h = line[:k]
    if line[k][:3] != [0, *trial.option.attack] or f != k % 2:
        raise ValueError("incorrect intervention")
    verify(trial, f, h, type(trace.policy))
    m, state = trial.alternate()
    g = Game(b, f)
    for e in h:
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("control mismatch")
    event = g.step(m)
    if event[3] != 0:
        raise ValueError("expected noncontact move")
    # Supply the correct player's plan at each first resumed decision.
    army, first, prefix = games.orient(b, f, h + [event], 1)
    after, y = branch(army, first, prefix, (other.plans[k - 1], state))
    tail = [event] + games.orient(army, first, after, 1)[2]
    if games.ev.arena.result(b, f, h + tail) != 1 - y or (y == 1 and len(tail) <= 4):
        raise ValueError("incorrect result or broken defence")
    return {"ply": k + 1, "option": asdict(trial.option), "tail": tail, "score": 1 - y}


def run(job, policy=Player):
    i, b, f = job
    h, y, a, z = games.verified(b, f, lambda: (Observer(policy), Observer(policy)))
    choices = []
    for s in (0, 1):
        if a[s].plans != z[s].plans or a[s].policy.trial != z[s].policy.trial:
            raise ValueError("inconsistent selection or plan")
        choices.append(resume(*games.orient(b, f, h, s), a[s], a[1 - s]))
    return {"block": i, "first": f, "events": h, "score": y, "offers": choices}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, openings())
