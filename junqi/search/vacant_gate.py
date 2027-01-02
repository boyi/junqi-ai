"""A forced trade leaves the mined square empty for a known mobile officer."""

import torch

from junqi._engine import extended_defence
from junqi.envs.game import reconstruct, rotate
from junqi.search import gate_trade, mine_guard, rail_escape, relay_guard, relay_pair
from junqi.search.advance140 import State
from junqi.search.evidence import Evidence
from junqi.search.guard import after
from junqi.search.rescue import Defence
from junqi.search.riposte import belief


def leading(row):
    return row.get(1, 0) > max(
        (mass for rank, mass in row.items() if rank != 1), default=0
    )


@torch.no_grad()
def proposal(actor, v, old):
    if not relay_guard.exposed(v, old):
        return
    gate = v.board.index(12) - 5
    b = after(list(v.board), *old)
    added = gate_trade.routes(b, gate) - gate_trade.routes(v.board, gate)
    if not added:
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.probes or g.danger:
        return
    rows = None
    for x in sorted(added):
        if 1 not in g.known[x] or len(g.known[x]) == 1:
            continue
        # A minimum winning rank of two means every recapture trades off.
        # Ensure the same mobile officer can enter the resulting vacancy.
        partners = [
            y
            for y, floor in relay_pair.pairs(b, x, gate)
            if floor == 2 and all(2 <= r <= 9 for r in g.known[y])
        ]
        if not partners:
            continue
        if rows is None:
            rows = belief(actor.search, v, Evidence(v.history), g.known)
        if not leading(rows[x]):
            continue
        masks = d.masks.copy()
        masks[x] = 1 << 1
        if not extended_defence(v.board, masks, v.quiet, old, 3, False, 30000):
            continue
        if not mine_guard.holds(d, old, 2):
            return
        m = relay_guard.choose(actor, d)
        if m is not None and m != old:
            return m, x, tuple(partners)
        return


class Cover(mine_guard.Pending):
    """Preserve the two real defensive replies after the conditional warning."""


class Player:
    """Experimental sibling of the two-rank warning, measured independently."""

    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    def step(self, own, seat, first, h, pending=None):
        action, post = self.base.step(own, seat, first, h, pending)
        if (
            not rail_escape.free(pending)
            or not isinstance(post, State)
            or not rail_escape.free(post)
        ):
            return action, post
        v = reconstruct(own, seat, first, h)
        change = proposal(self.actor, v, rotate(action, seat))
        if change is None:
            return action, post
        m, _, _ = change
        return rotate(m, seat), Cover(post, v, m, 2)
