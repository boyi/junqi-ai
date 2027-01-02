"""Post-hoc replays of one decision only. Never count these as extra games."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import mine_guard, relay_guard
from junqi.search.advance140 import State
from junqi.search.rescue import Defence
from scripts import conditional192, fresh192, relay_trial
from scripts.branch_audit import unchanged
from scripts.fresh192 import games
from scripts.last192 import defend, ending, unresolved


class Branch:
    def __init__(self, ply, depth, choice):
        self.base = relay_trial.Record(False).player
        self.ply, self.depth, self.choice = ply, depth, choice
        self.hit = None

    def step(self, own, side, first, h, pending=None):
        a, post = self.base.step(own, side, first, h, pending)
        if len(h) != self.ply:
            return a, post
        if pending not in (None, State()) or post != State():
            raise ValueError("pending plan")
        v = reconstruct(own, side, first, h)
        old = rotate(a, side)
        if self.depth is None:
            # Diagnostic only. Test the sole remaining move without promising
            # a defence when the bounded loss search is inconclusive.
            options = unresolved(v, 4)
            if len(options) != 1 or old in options:
                raise ValueError("expected one unresolved branch")
            m = options[0]
            self.hit = len(h), m, pending, None
            return rotate(m, side), None
        if self.choice is None:
            # Apply the conditional rule only once, then let 191 finish.
            d = conditional192.possible(v, old)
            m = relay_guard.choose(self.base.actor, d) if d else None
        else:
            m = defend(v, old, self.depth)[2][self.choice]
        if not m or m == old or not mine_guard.holds(Defence(v), m, self.depth, 50000):
            raise ValueError("missing alternative")
        next_state = mine_guard.Pending(post, v, m, self.depth - 1)
        self.hit = len(h), m, pending, next_state
        return rotate(m, side), next_state


def replay(job):
    i, r, k, depth, choice = job
    b, f, h = r["board"], r["first"], r["events"]

    def make():
        return Branch(k, depth, choice), games.ev.web.player

    line, y, a, z = games.verified(b, f, make)
    hit = a[0].hit
    if not hit or hit != z[0].hit or line[:k] != h[:k] or line[k] == h[k]:
        raise ValueError("inconsistent branch")
    v = reconstruct(private_setup(b, 0), 0, f, h[:k])
    player = make()[0]
    for army in (b, *draws(v, 4, 19102)):
        for args in unchanged(v, army, f, h[:k]):
            action, post = player.step(*args, hit[2])
            if rotate(action, args[1]) != hit[1] or post != hit[3]:
                raise ValueError("branch changed with seat or hidden ranks")
    if depth and y == 0 and len(line) <= k + 2 * depth:
        raise ValueError("defence failed")
    return {
        "game": i,
        "ply": k + 1,
        "move": hit[1],
        "score": y,
        "length": len(line),
        "reason": ending(b, f, line),
        "tail": line[k:],
    }


def jobs(rows):
    for i, ply, depth in ((4, 88, 3), (33, 49, 2), (76, 44, 2)):
        r = rows[i - 1]
        k = ply - 1
        v = reconstruct(private_setup(r["board"], 0), 0, r["first"], r["events"][:k])
        good = defend(v, tuple(r["events"][k][1:3]), depth)[2]
        for j in range(len(good)):
            yield i, r, k, depth, j
    yield 9, rows[8], 56, 3, None
    yield 76, rows[75], 35, None, None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, replay, jobs(list(fresh192.read(a.source))))
