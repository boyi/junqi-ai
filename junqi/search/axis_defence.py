"""After orientation, decline proven short losses that have a certified escape."""

import torch

from junqi._engine import extended_defence
from junqi.envs.game import reconstruct, rotate
from junqi.search import intercept, mine_guard, rail_escape
from junqi.search.advance140 import State
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


def options(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if len(v.actions) < 2:
        return
    d = Defence(v)
    for depth in (2, 3):
        # An unresolved search cannot veto the incumbent. Require a shared
        # forcing line AND an unconditional response tree for the replacement.
        if not extended_defence(v.board, d.masks, v.quiet, old, depth, False, 100000):
            continue
        safe = intercept.holds(d, v.actions, depth)
        if old in safe:
            raise ValueError("contradictory proofs")
        if safe:
            if depth == 2:
                longer = intercept.holds(d, sorted(safe), 3)
                if longer:
                    return d, 3, longer
            return d, depth, safe
        return


class Cover(mine_guard.Pending):
    """Use the existing public defender to fulfill the remaining turns."""


class Player:
    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        a, post = self.base.step(own, seat, first, h, pending)
        if (
            not rail_escape.free(pending)
            or not isinstance(post, State)
            or not rail_escape.free(post)
        ):
            return a, post
        v = reconstruct(own, seat, first, h)
        offer = options(v, rotate(a, seat))
        if offer is None:
            return a, post
        d, depth, safe = offer
        m = rail_escape.choose(self.actor, d, safe)
        return rotate(m, seat), Cover(post, v, m, depth - 1)
