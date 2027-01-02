"""Scan all control moves regardless of score; replay every possible divergence."""

import argparse
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import rail_escape
from scripts import cross193, fresh192, relay_trial
from scripts.fresh192 import games


def screen(own, first, h):
    """Ignore commitments, so this can overestimate but never miss an entry."""
    mem = Memory(own, 0, first)
    for k, e in enumerate(h):
        if e[0] == 0 and rail_escape.escapes(mem.decision(), tuple(e[1:3])):
            return k
        mem.push(e)


class Record:
    def __init__(self):
        self.player = rail_escape.Player(relay_trial.Record(False).player)
        self.changes = []

    def step(self, own, seat, first, h, pending=None):
        a, post = self.player.step(own, seat, first, h, pending)
        if isinstance(post, rail_escape.Cover):
            self.changes.append((len(h), rotate(a, seat), pending, post))
        return a, post


def play(job):
    i, r = job
    b, f, h = r["board"], r["first"], r["events"]
    t = screen(private_setup(b, 0), f, h)
    row = {
        "game": i,
        "before": r["score"],
        "score": r["score"],
        "screen": t,
        "entries": [],
    }
    if t is None:
        return row
    line, y, a, z = games.verified(b, f, lambda: (Record(), games.ev.web.player))
    changes = a[0].changes
    if changes != z[0].changes:
        raise ValueError("asymmetric plan")
    if not changes:
        if line != h:
            raise ValueError("unexplained difference")
        return row
    k = changes[0][0]
    if k < t or line[:k] != h[:k] or line[k] == h[k]:
        raise ValueError("wrong divergence")
    for change in changes:
        relay_trial.check(change, b, f, a[0].player)
        if y == 0 and len(line) <= change[0] + 4:
            raise ValueError("lost within two enemy turns")
    row.update(score=y, entries=[c[0] for c in changes], tail=line[k:])
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--earlier", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    read = fresh192.read if a.earlier else cross193.read
    games.write(a.output, a.workers, play, enumerate(read(a.source), 1))
