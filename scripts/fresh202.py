"""Collect both players' first qualifying decision; branch without resetting plans."""

import argparse
from dataclasses import asdict
from pathlib import Path
from random import Random

from junqi._engine import Game

from junqi.envs.game import deal, private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from scripts import fresh201, paired200
from scripts.branch_audit import unchanged
from scripts.fresh198 import STYLES, fresh192, games, player
from scripts.reverse201 import candidate
from scripts.save_worlds import Prefix

SEED = 4501202


def openings(seed=SEED):
    rng = Random(seed)
    for i, x in enumerate(STYLES):
        for j, y in enumerate(STYLES):
            b = deal(rng, "test", x, y)
            for f in (0, 1):
                yield i * len(STYLES) + j, b, f


def schedule(seed=SEED):
    rows = list(openings(seed))
    halves = {h for _, b, _ in rows for h in fresh192.check.layout(b)}
    if len(rows) != 72 or len(halves) != 72:
        raise ValueError("duplicate test formation")
    fresh201.fresh199.check(halves)
    for _, _, b, _ in fresh201.fresh199.openings():
        if halves & fresh192.check.layout(b):
            raise ValueError("used by 199")
    for split in fresh201.scenario199.SPLITS:
        for _, _, a, b, _ in fresh201.scenario199.schedule(split):
            if any(halves & fresh192.check.layout(t) for t in (a, b)):
                raise ValueError("drill formation")
    for _, b in paired200.schedule():
        if halves & fresh192.check.layout(b):
            raise ValueError("used by 200")
    rng = Random(fresh201.SEED)
    for x in STYLES:
        for y in STYLES:
            if halves & fresh192.check.layout(deal(rng, "test", x, y)):
                raise ValueError("used by 201")
    return rows


class Trace:
    def __init__(self):
        self.first = None
        self.plans = {}

    def step(self, own, seat, f, h, pending):
        k = len(h)
        args = own, seat, f, h, pending
        if self.first is None and k >= 30:
            old, new, r = candidate().compare(*args)
            if r is not None:
                if player().step(*args) != old or old[1] != new[1]:
                    raise ValueError("control mismatch")
                v = reconstruct(own, seat, f, h)
                contact = tuple(bool(v.board[m[1]]) for m in (r.search, r.prior))
                self.first = (k, r, contact)
        else:
            old = player().step(*args)
        self.plans[k] = old[1]
        return old


class Resume:
    """Private state at the boundary is local to one side, independent of seat."""

    def __init__(self, at, before, play):
        self.at, self.before, self.play = at, before, play
        self.posts = []

    def step(self, own, s, f, h, pending):
        if len(h) == self.at:
            if pending is not None:
                raise ValueError("expected only a fixed prefix")
            pending = self.before
        m, state = self.play.step(own, s, f, h, pending)
        self.posts.append(state)
        return m, state


def branch(b, f, h, plans):
    def make():
        return tuple(
            Prefix(Resume(len(h) + s, plans[s], player()), h, s) for s in (0, 1)
        )

    line, y, a, z = games.verified(b, f, make)
    if line[: len(h)] != h or any(
        p.player.posts != q.player.posts for p, q in zip(a, z, strict=True)
    ):
        raise ValueError("different prefix or plan")
    return line[len(h) :], y


def change(b, f, line, trace, other):
    if trace.first is None:
        return None
    k, r, contact = trace.first
    h = line[:k]
    if h and (line[k][:3] != [0, *r.search] or f != k % 2):
        raise ValueError("wrong orientation")
    row = {"ply": k + 1, "decision": asdict(r), "contact": contact}
    if contact[0] == contact[1]:
        return row
    v = reconstruct(private_setup(b, 0), 0, f, h)
    post = trace.plans[k]
    for board in draws(v, 2, 20200 + k):
        for setup, seat, first, raw in unchanged(v, board, f, h):
            old, new, reason = candidate().compare(
                setup, seat, first, raw, trace.plans[k - 2]
            )
            if (
                reason != r
                or old != (rotate(r.search, seat), post)
                or new != (rotate(r.prior, seat), post)
            ):
                raise ValueError("different hidden-army decision")
    # Force only the selected move and supply each side's own plan on resumption.
    g = Game(b, f)
    for e in h:
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("inconsistent prefix")
    event = g.step(r.prior)
    # After the forced move it is the opponent's turn. Rotate to keep the
    # resuming player at index zero, then map the tail and score back.
    army, first, events = games.orient(b, f, h + [event], 1)
    tail, score = branch(army, first, events, (other.plans[k - 1], post))
    row.update(tail=[event] + games.orient(army, first, tail, 1)[2], score=1 - score)
    return row


def run(job):
    i, b, f = job
    h, y, a, z = games.verified(b, f, lambda: (Trace(), Trace()))
    choices = []
    for s in (0, 1):
        if a[s].plans != z[s].plans or a[s].first != z[s].first:
            raise ValueError("different seat decisions")
        choices.append(change(*games.orient(b, f, h, s), a[s], a[1 - s]))
    return {"block": i, "first": f, "events": h, "score": y, "choices": choices}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, schedule())
