"""Offline experiment: a possible engineer with a confirmed supporting attacker."""

import argparse
from copy import copy
from pathlib import Path

from junqi._engine import extended_defence

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import mine_guard, relay_guard
from junqi.search.advance140 import State
from junqi.search.rescue import Defence
from scripts import fresh192, relay_trial
from scripts.fresh192 import games


def possible(v, old):
    if not relay_guard.exposed(v, old):
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.probes or g.danger:
        return
    if next(attackers(d, old), None) is not None:
        return d


def attackers(d, old):
    v, g = d.v, d.guard
    # Only the geometry and the attack proof condition on one plausible rank.
    # Never condition the original coverage test or the replacement defence.
    branch = copy(d)
    branch.guard = copy(g)
    for x, ranks in sorted(g.known.items()):
        if 1 not in ranks or len(ranks) == 1:
            continue
        branch.guard.known = {**g.known, x: {1}}
        if relay_guard.engineer(branch, old) != x:
            continue
        if not mine_guard.holds(d, old, 2):
            return
        masks = d.masks.copy()
        masks[x] = 1 << 1
        if extended_defence(v.board, masks, v.quiet, old, 3, False, 20000):
            yield x


class Hedge(mine_guard.Pending):
    """Use 191's ordinary continuation after the first defensive move."""


class Player:
    def __init__(self):
        self.base = relay_trial.Record(False).player
        self.changes = []

    def step(self, own, side, first, h, pending=None):
        action, post = self.base.step(own, side, first, h, pending)
        if (
            relay_guard.eligible(pending)
            and isinstance(post, State)
            and relay_guard.eligible(post)
        ):
            v = reconstruct(own, side, first, h)
            old = rotate(action, side)
            d = possible(v, old)
            m = relay_guard.choose(self.base.actor, d) if d else None
            if m is not None and m != old:
                keep = State(warned=post.warned, early=post.early)
                after = Hedge(keep, v, m, 2)
                self.changes.append((len(h), m, pending, after))
                return rotate(m, side), after
        return action, post


def screen(own, first, events):
    """Superset of policy triggers. Check every actual quiet decision, ignoring plans."""
    mem = Memory(own, 0, first)
    for k, e in enumerate(events):
        if e[0] == 0 and not e[3] and -13 in mem.board[45:55]:
            old = tuple(e[1:3])
            d = possible(mem.decision(), old)
            if d and any(
                m != old and mine_guard.holds(d, m, 3, 30000)
                for m in relay_guard.candidates(d)
            ):
                return k
        mem.push(e)


def run(job, player=Player):
    i, r = job
    b, f, old = r["board"], r["first"], r["events"]
    t = screen(private_setup(b, 0), f, old)
    row = {
        "game": i,
        "before": r["score"],
        "score": r["score"],
        "screen": t,
        "entries": [],
    }
    if t is None:
        return row
    line, y, a, z = games.verified(b, f, lambda: (player(), games.ev.web.player))
    changes = a[0].changes
    if changes != z[0].changes:
        raise ValueError("plans changed with seat")
    if not changes:
        if line != old:
            raise ValueError("different control")
        return row
    k = changes[0][0]
    if t > k or line[:k] != old[:k] or line[k] == old[k]:
        raise ValueError("bad first divergence")
    # Once and Player have the same first decision. Recheck the underlying
    # decision without carrying audit logging between sampled worlds.
    for change in changes:
        relay_trial.check(change, b, f, Player())
        if not y and len(line) <= change[0] + 6:
            raise ValueError("failed defence")
    row.update(entries=[c[0] for c in changes], score=y, tail=line[k:])
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, run, enumerate(fresh192.read(a.source), 1))
