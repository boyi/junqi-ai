"""Compare a counterattack with the quiet incumbent on the same public history."""

from dataclasses import dataclass

from junqi._engine import coverage_status, extended_defence
from junqi.envs.game import BASES, Action, reconstruct, rotate
from junqi.search import mine_guard, route_attack, tempo205
from junqi.search.advance140 import State
from junqi.search.census206 import Census
from junqi.search.evidence import combat
from junqi.search.opening_vote import mirror
from junqi.search.paired_reply import check
from junqi.search.rail_escape import free
from junqi.search.reflection import action
from junqi.search.rescue import Defence


def screened(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal incumbent")
    return bool(
        v.history
        and v.history[-1][0] == 1
        and not v.board[old[1]]
        and v.quiet < 64
        and sum(x < 0 for x in v.board) <= 9
        and sum(
            x < 0 and i not in BASES and (i >= 10 or v.moved[i])
            for i, x in enumerate(v.board)
        )
        <= 3
        and any(j not in BASES and v.board[j] == -13 for _, j in v.actions)
    )


def options(v, old, *, budget=45000):
    if not screened(v, old):
        return ()
    if v.board.index(12) % 5 < 2:
        return tuple(action(m) for m in options(mirror(v), action(old), budget=budget))
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or g.probes:
        return ()
    live = {
        i for i, r in enumerate(d.masks) if i not in BASES and r & route_attack.MOBILE
    }
    if len(live) not in (2, 3):
        return ()
    result = []
    for m in sorted(g.allowed):
        i, j = m
        if j not in live or 11 in g.known[j]:
            continue
        outcomes = {combat(v.board[i], r) for r in g.known[j]}
        if 1 not in outcomes and 2 in outcomes:
            continue
        if coverage_status(v.board, d.masks, v.quiet, m, 3, budget) is True:
            result.append(m)
    return tuple(result)


@dataclass(frozen=True)
class Offer:
    move: Action
    favorable: int
    total: int
    conditional: bool


def last(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal incumbent")
    return bool(
        v.history
        and v.history[-1][0] == 1
        and v.quiet < 64
        and not v.board[old[1]]
        and all(i == old[0] for i, _ in v.actions)
        and any(v.board[j] == -13 and j not in BASES for _, j in v.actions)
    )


def count(v, m, conditional):
    c = Census(v, [m[1]])
    favorable = sum(n for (r,), n in c.counts.items() if combat(v.board[m[0]], r) == 1)
    return Offer(m, favorable, c.total, conditional)


def race(d, old, budget):
    """Every move guaranteed to survive one round has a three-turn refutation.

    A negative depth-one check alone is not a forced loss. It just means
    that the move lacks the same short-term guarantee. Only take that risk
    if winning the combat buys three turns against ALL possible responses.
    """
    v = d.v
    if not extended_defence(v.board, d.masks, v.quiet, old, 3, False, budget):
        return
    for m in v.actions:
        protected = coverage_status(v.board, d.masks, v.quiet, m, 1, budget)
        if protected is None:
            return
        if protected and not extended_defence(
            v.board, d.masks, v.quiet, m, 3, False, budget
        ):
            return
    for m in sorted(d.guard.allowed):
        i, j = m
        if j in BASES or not v.board[j]:
            continue
        ranks = d.guard.known[j]
        if {combat(v.board[i], r) for r in ranks} != {1, 3}:
            continue
        # Keep the full inventory projection for all other enemy pieces.
        # Narrow only the target, and only for the observed win branch.
        masks = d.masks.copy()
        masks[j] = sum(1 << r for r in ranks if combat(v.board[i], r) == 1)
        if coverage_status(v.board, masks, v.quiet, m, 3, budget) is True:
            offer = count(v, m, True)
            if offer.favorable * 2 > offer.total:
                return offer


def choose(v, old, *, budget=45000, allow_race=True, allow_pressure=True):
    isolated = allow_race and last(v, old)
    if not isolated and not (allow_pressure and screened(v, old)):
        return
    if v.board.index(12) % 5 < 2:
        r = choose(
            mirror(v),
            action(old),
            budget=budget,
            allow_race=allow_race,
            allow_pressure=allow_pressure,
        )
        if r:
            return Offer(action(r.move), r.favorable, r.total, r.conditional)
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes:
        return
    if allow_pressure:
        for m in options(v, old, budget=budget):
            outcomes = {combat(v.board[m[0]], r) for r in g.known[m[1]]}
            if 1 in outcomes and 2 not in outcomes:
                offer = count(v, m, False)
                if offer.favorable * 2 > offer.total:
                    return offer
    if isolated:
        return race(d, old, budget)


@dataclass(frozen=True)
class OnCapture:
    guard: mine_guard.Pending


def replaceable(state, post):
    """Only relax a 205 checkpoint, never an unrelated defence plan."""
    if isinstance(state, tempo205.Checkpoint):
        if (
            state.remaining.depth == 2
            and free(state.remaining.base)
            and type(post) is mine_guard.Pending
            and post.depth == 1
            and post.token is None
            and free(post.base)
        ):
            return post.base, True
        return None
    if not isinstance(post, State) or not free(post):
        return None
    if free(state):
        return post, True
    if (
        type(state) is mine_guard.Pending
        and state.depth == 1
        and state.token is None
        and free(state.base)
    ):
        return post, False


class Player:
    def __init__(self, base, *, pressure=True):
        self.base = base
        self.actor = base.actor
        self.pressure = pressure

    def step(self, own, seat, first, h, pending=None):
        args = own, seat, first, h
        if isinstance(pending, OnCapture):
            guard = pending.guard
            v = reconstruct(*args)
            guard.validate(v)
            return self.base.step(*args, guard if v.history[-2][3] == 1 else guard.base)
        result = self.base.step(*args, pending)
        a, post = result
        permit = replaceable(pending, post)
        if not permit:
            return result
        state, allow_race = permit
        v = reconstruct(*args)
        offer = choose(
            v, rotate(a, seat), allow_race=allow_race, allow_pressure=self.pressure
        )
        if not offer:
            return result
        guard = mine_guard.Pending(state, v, offer.move, 2)
        future = OnCapture(guard) if offer.conditional else guard
        return rotate(offer.move, seat), future
