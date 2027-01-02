"""Price the first public hedge once. The actor never receives an opposing setup."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws, public
from junqi.search import relay_guard
from junqi.search.advance140 import State
from scripts import conditional192, cost193, cross193, fresh192, once192, relay_trial
from scripts.branch_audit import unchanged
from scripts.fresh192 import games


@dataclass(frozen=True)
class Quote:
    ply: int
    old: tuple
    new: tuple
    panels: tuple


class Player:
    """One instance per match. Unchanged moves retain every pending promise."""

    def __init__(self, accept=cost193.robust):
        self.base = relay_trial.Record(False).player
        self.accept = accept
        self.quote = None
        self.inputs = None

    def step(self, own, seat, first, h, pending=None):
        a, post = self.base.step(own, seat, first, h, pending)
        if (
            self.quote is not None
            or not relay_guard.eligible(pending)
            or not isinstance(post, State)
            or not relay_guard.eligible(post)
        ):
            return a, post
        v = reconstruct(own, seat, first, h)
        old = rotate(a, seat)
        alternative = cost193.assess(self.base.actor, v, old)
        if alternative is None:
            return a, post
        m, panels = alternative
        self.quote = Quote(len(h), old, m, panels)
        self.inputs = v, pending
        if not self.accept(panels):
            return a, post
        keep = State(warned=post.warned, early=post.early)
        return rotate(m, seat), conditional192.Hedge(keep, v, m, 2)


def verify(player, army, first):
    """Repeat the decision and plan on two compatible substitute armies in both seats."""
    v, pending = player.inputs
    q = player.quote
    expected = None
    for b in (army, *draws(v, 2, 19303)):
        for args in unchanged(v, b, first, public(v)):
            test = Player()
            a, post = test.step(*args, pending)
            actual = rotate(a, args[1]), post
            if test.quote != q or (expected is not None and expected != actual):
                raise ValueError("changed cost, decision or plan")
            expected = actual


def run(job):
    i, r, offer = job
    h = r["events"]
    b, f = r["board"], r["first"]
    other = once192.validate(i, r, offer)
    if not offer["entries"]:
        k = conditional192.screen(private_setup(b, 0), f, h)
        if k != offer["screen"]:
            raise ValueError("incorrect screen")
        if k is not None:
            # A live commitment can veto a screen hit. Replay instead of
            # assuming the control remains unchanged in this case.
            line, _, a, z = games.verified(
                b, f, lambda: (Player(), games.ev.web.player)
            )
            if line != h or a[0].quote is not None or z[0].quote is not None:
                raise ValueError("missed hedge")
        return {"game": i}
    if len(offer["entries"]) != 1:
        raise ValueError("not a single intervention")
    line, y, a, z = games.verified(b, f, lambda: (Player(), games.ev.web.player))
    q = a[0].quote
    k = offer["entries"][0]
    if (
        q is None
        or z[0].quote != q
        or a[0].inputs != z[0].inputs
        or q.ply != k
        or tuple(h[k][1:3]) != q.old
        or tuple(other[k][1:3]) != q.new
    ):
        raise ValueError("misaligned public proposal")
    if line != (other if cost193.robust(q.panels) else h):
        raise ValueError("unexpected continuation")
    verify(a[0], b, f)
    return {"game": i, "quote": asdict(q), "score": y}


def jobs(source, offers, earlier):
    controls = fresh192.read if earlier else cross193.read
    with offers.open() as src:
        for i, (r, z) in enumerate(
            zip(controls(source), map(json.loads, src), strict=True), 1
        ):
            yield i, r, z


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("offers", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--earlier", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.results, a.workers, run, jobs(a.source, a.offers, a.earlier))
