"""Cover a three-turn flag attack through a vacant back-rank entrance."""

import torch

from junqi._engine import extended_defence, moves
from junqi.envs.game import reconstruct, rotate
from junqi.search import intercept, mine_guard, rail_escape
from junqi.search.advance140 import State
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


class Cover(mine_guard.Pending):
    """The existing plan follower checks and plays the next two replies."""


def options(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if len(v.actions) < 2 or v.board[old[1]] or v.quiet >= 65:
        return
    b = after(list(v.board), *old)
    flag = b.index(12)
    entries = {i - 5 for i in (flag - 1, flag + 1) if not b[i] and not b[i - 5]}
    # Overestimate reach cheaply, then insist on a proof using all ranks.
    if not entries or not any(
        j in entries for _, j in moves([-1 if x == -13 else x for x in b], 1)
    ):
        return
    d = Defence(v)
    if d.guard.forced or d.guard.danger or d.guard.probes:
        return
    if not extended_defence(v.board, d.masks, v.quiet, old, 3, False, 100000):
        return
    safe = intercept.holds(d, v.actions, 3)
    if old in safe:
        raise ValueError("contradictory proofs")
    if safe:
        return d, safe


class Player:
    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        action, post = self.base.step(own, seat, first, h, pending)
        if (
            not rail_escape.free(pending)
            or not isinstance(post, State)
            or not rail_escape.free(post)
        ):
            return action, post
        v = reconstruct(own, seat, first, h)
        result = options(v, rotate(action, seat))
        if not result:
            return action, post
        new = rail_escape.choose(self.actor, *result)
        return rotate(new, seat), Cover(post, v, new, 2)
