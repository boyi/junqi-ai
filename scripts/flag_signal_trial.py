"""Replay selected archive games at full search strength with a single intervention."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.envs.game import reconstruct, rotate
from junqi.search.advance140 import State
from scripts import flag_signal_guard as guard
from scripts import mine_guard_rival, save_trial
from scripts.flag_location_rows import games
from scripts.flag_location_trial import CONTROL


class Player:
    """One instance per game. Do not cancel an existing tactical plan."""

    def __init__(self, base, model, propose=guard.proposal):
        self.propose = propose
        self.base = base
        self.model = model
        self.seen = False
        self.change = None

    def step(self, own, seat, first, events, pending=None):
        m, post = self.base.step(own, seat, first, events, pending)
        if not self.seen:
            v = reconstruct(own, seat, first, events)
            if any(j in (1, 3) for _, j in v.actions):
                self.seen = True
                if (
                    any(v.board[h] != -13 for h in (1, 3))
                    or pending not in (None, State())
                    or post != State()
                ):
                    return m, post
                plan = self.propose(self.base.actor, self.model, v, rotate(m, seat))
                if plan and plan["accepted"]:
                    self.change = (len(events), plan["old"], plan["new"])
                    m = rotate(plan["new"], seat)
        return m, post


def run(item, *, model):
    g, plan = item
    b, f = g["board"], g["first"]
    other = mine_guard_rival.Rival() if g["group"] == "182" else games.ev.web.player

    def base():
        return save_trial.incumbent() if g["group"] in CONTROL else games.ev.web.player

    h, y, *_ = games.verified(b, f, lambda: (base(), other))
    if (h, y) != (g["events"], g["score"]):
        raise ValueError("reference game changed")
    line, z, players, opposite = games.verified(
        b, f, lambda: (Player(base(), model), other)
    )
    change = players[0].change
    if change != opposite[0].change:
        raise ValueError("seat changed the decision")
    row = {"key": g["key"], "base": y, "score": z}
    if not change:
        if h != line:
            raise ValueError("changed play without intervention")
        return row
    t, old, new = change
    if (
        list(old) != plan["old"]
        or list(new) != plan["new"]
        or h[:t] != line[:t]
        or h[t][:3] != [0, *old]
        or line[t][:3] != [0, *new]
    ):
        raise ValueError("unexpected intervention")
    return dict(row, ply=t, old=old, new=new, missed=b[old[1]] == -12, suffix=line[t:])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("checks", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    jobs = []
    with a.archive.open() as src, a.checks.open() as checks:
        for g, r in zip(map(json.loads, src), map(json.loads, checks), strict=True):
            if g["key"] != r["key"]:
                raise ValueError("mismatched keys")
            if r["plan"] and r["plan"]["accepted"]:
                jobs.append((g, r["plan"]))
    games.write(a.output, a.workers, partial(run, model=guard.load()), jobs)
