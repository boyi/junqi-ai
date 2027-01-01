"""Reopen the rescue decision exactly once, after the public reply."""

from dataclasses import dataclass, field

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, margin
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check


@dataclass(frozen=True)
class State:
    base: advance140.State = field(default_factory=advance140.State)
    spent: bool = False
    follow: advance140.Promise | None = None


def exposed_mover(actor, v, m, prior):
    """Did the officer we just moved step back into clean capture range?"""
    check(v)
    i, j = m
    if i != prior[1] or v.board[j] or not 5 <= v.board[i] <= 8:
        return False
    e = Evidence(v.history)
    g = Guard(v, e)
    rows = margin.forecast(actor, v, e, g)
    return margin.exposed(g, rows, m, only=j) >= 1


class Player:
    """One immediate recheck, without extending the intervention on each new threat."""

    def __init__(self, base, *, mode="all"):
        if mode not in ("once", "mover", "all"):
            raise ValueError("unknown follow-up")
        self.actor, self.base, self.mode = base.actor, base, mode

    @torch.no_grad()
    def step(self, own, seat, first, events, pending=None):
        state = pending or State()
        raw, post = self.base.step(own, seat, first, events, state.base)
        if state.spent and not state.follow:
            return raw, State(post, True)
        v = reconstruct(own, seat, first, events)
        check(v)
        m = rotate(raw, seat)
        if state.follow:
            state.follow.depth(v)
            if self.mode == "mover" and not exposed_mover(
                self.actor, v, m, state.follow.move
            ):
                return raw, State(post, True)
        q = margin.propose(self.actor, v, m)
        if not q:
            return raw, State(post, state.spent)
        if state.base != advance140.State() or post != advance140.State():
            return raw, State(post, True)
        follow = None
        if not state.spent and self.mode != "once":
            follow = advance140.Promise(v, q.new)
        return rotate(q.new, seat), State(post, True, follow)
