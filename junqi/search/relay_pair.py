"""Recheck both ranks needed for a possible three-turn relay attack."""

from copy import copy
from dataclasses import dataclass
from math import fsum

import torch

from junqi._engine import extended_defence, moves
from junqi.envs.game import reconstruct, rotate
from junqi.search import gate_trade, mine_guard, rail_escape, relay_guard
from junqi.search.advance140 import State
from junqi.search.evidence import Evidence
from junqi.search.guard import after
from junqi.search.rescue import Defence
from junqi.search.riposte import belief
from junqi.search.sampling import supported

MIN_SUPPORT = 0.75


@dataclass(frozen=True)
class Risk:
    engineer: int
    partner: int
    ranks: tuple
    support: float


def pairs(b, x, gate):
    """One officer must reach the gate after every possible immediate recapture."""
    home = list(b)
    home[x], home[gate] = 0, -1
    guards = [i for i, j in moves(home, 0) if j == gate]
    if not guards:
        return
    targets = None
    floor = 2
    for i in guards:
        rank = home[i] if 2 <= home[i] <= 9 else 0
        floor = max(floor, rank + 1)
        away = [-2 if r == -13 else r for r in home]
        away[i], away[gate] = 0, rank
        sources = {j for j, z in moves(away, 1) if z == gate}
        targets = sources if targets is None else targets & sources
    for y in sorted(targets):
        yield y, floor


def risks(v, old, actor):
    if not relay_guard.exposed(v, old):
        return
    gate = v.board.index(12) - 5
    b = after(list(v.board), *old)
    added = gate_trade.routes(b, gate) - gate_trade.routes(v.board, gate)
    if not added:
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes:
        return
    e = Evidence(v.history)
    rows = None
    for x in sorted(added):
        if 1 not in g.known[x]:
            continue
        for y, floor in pairs(b, x, gate):
            if not any(floor <= r <= 9 for r in g.known[y]):
                continue
            if rows is None:
                rows = belief(actor.search, v, e, g.known)
            px = rows[x].get(1, 0)
            if px < MIN_SUPPORT:
                continue
            conditioned = copy(e)
            conditioned.options = {**e.options, e.at[x]: {1}}
            ranks = tuple(
                sorted(r for r in supported(conditioned)[y] if floor <= r <= 9)
            )
            # A conservative overlap score, not a calibrated joint probability.
            support = px + fsum(rows[y][r] for r in ranks) - 1
            if not ranks or support < MIN_SUPPORT:
                continue
            masks = d.masks.copy()
            masks[x] = 2
            masks[y] = sum(1 << r for r in ranks)
            if extended_defence(v.board, masks, v.quiet, old, 3, False, 30000):
                yield d, Risk(x, y, ranks, support)


@torch.no_grad()
def proposal(actor, v, old):
    for d, risk in risks(v, old, actor):
        # Both safety checks use the original, unrestricted masks.
        if not mine_guard.holds(d, old, 2):
            return
        m = relay_guard.choose(actor, d)
        if m is not None and m != old:
            return m, risk
        return


class Cover(mine_guard.Pending):
    """The ordinary 191 follower is responsible for the two remaining replies."""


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
        result = proposal(self.actor, v, rotate(action, seat))
        if not result:
            return action, post
        m, _ = result
        return rotate(m, seat), Cover(post, v, m, 2)
