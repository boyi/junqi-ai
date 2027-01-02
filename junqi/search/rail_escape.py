"""Repair a two-turn loss when a railway turn rules out an ordinary attacker."""

import torch

from junqi._engine import extended_defence
from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.search import intercept, mine_guard
from junqi.search.advance140 import State
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


class Cover(mine_guard.Pending):
    """The inner mine defender will play the remaining proved reply."""


def free(state):
    return state is None or (
        isinstance(state, State) and state.promise is None and state.base is None
    )


def escapes(v, old):
    """Require both a common losing line and a defence against every public reply."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    if len(v.actions) == 1:
        return
    d = Defence(v)
    if not d.check([old], 2, False):
        return
    safe = intercept.holds(d, v.actions, 2)
    if old in safe:
        raise ValueError("conflicting certificates")
    if safe:
        return d, safe


def choose(actor, d, safe):
    """Prefer longer resistance. Failing to prove a loss never qualifies a move."""
    v = d.v
    for depth in (3, 4):
        remaining = {
            m
            for m in safe
            if not extended_defence(v.board, d.masks, v.quiet, m, depth, False, 50000)
        }
        if not remaining:
            break
        safe = remaining
        if len(safe) == 1:
            break
    pool = safe & d.guard.allowed or safe
    if len(pool) == 1:
        return next(iter(pool))
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    return max((m for m in v.actions if m in pool), key=prior.__getitem__)


class Player:
    """Wrap 191. Never disturb a live attack, defence or other continuation."""

    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        a, post = self.base.step(own, seat, first, h, pending)
        # An expiring one-turn cover has already been honored by the base.
        # A new two-turn proof preserves it and also covers the next attack.
        ready = free(pending) or isinstance(pending, Cover) and pending.depth == 1
        if not ready or not isinstance(post, State) or not free(post):
            return a, post
        v = reconstruct(own, seat, first, h)
        result = escapes(v, rotate(a, seat))
        if not result:
            return a, post
        move = choose(self.actor, *result)
        return rotate(move, seat), Cover(post, v, move, 1)
