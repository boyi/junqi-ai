"""Protect the last two movers through a reply and a contingent follow-up."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.envs.game import BASES, Action, reconstruct, rotate
from junqi.search import active
from junqi.search.advance140 import State
from junqi.search.endgame import mobile
from junqi.search.evidence import combat, turns
from junqi.search.guard import after


def eligible(board, quiet, old):
    return quiet < 65 and not board[old[1]] and mobile(board, 0) == 2


def hazards(v, old, known):
    """Possible captures or trades, accounting for engineer-only turns."""
    return threats(after(list(v.board), *old), known)


def threats(board, known):
    b = list(board)
    occupied = {i for i, r in enumerate(b) if r}
    for i, ranks in known.items():
        b[i] = -min(ranks)
    return frozenset(
        (i, j, rank)
        for i, j in moves(b, 1)
        if j not in BASES and 1 <= b[j] <= 10
        for rank in known[i]
        if rank <= 10
        and (rank == 1 or not turns(i, j, occupied))
        and combat(rank, b[j]) in (1, 3)
    )


@dataclass(frozen=True)
class Rescue:
    old: Action
    move: Action
    choices: int
    extra: bool


@torch.no_grad()
def propose(actor, v, old):
    active.p.check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    if not eligible(v.board, v.quiet, old) or len({i for i, _ in v.actions}) != 2:
        return None
    d = active.p.Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes or not hazards(v, old, g.known):
        return None
    pool = [
        m
        for m in v.actions
        if m in g.allowed
        and m not in g.hangs
        and m[1] not in BASES
        and not v.board[m[1]]
        and m != old
    ]
    safe = active.options(d, pool, 1, False)
    if (
        not safe
        or active.p.blockade.analyze(v, old).can_win
        or active.windows(v, [old])[old]
        or active.p.prove(v, g.known)[1]
    ):
        return None
    # If 140 already guarantees survival for three replies, retain that
    # horizon as well as the two independent movers on the first two.
    extra = bool(active.p.holds(d, [old], 3))
    pool = active.options(d, safe, 2, extra)
    if not pool:
        return None
    prior = dict(zip(v.actions, active.p.neural_prior(actor, v), strict=True))
    return Rescue(old, max(pool, key=prior.get), len(pool), extra)


def follow(actor, v, old, extra):
    active.p.check(v)
    d = active.p.Defence(v)
    if active.options(d, [old], 1, extra):
        return old
    safe = active.options(d, v.actions, 1, extra)
    if not safe:
        raise ValueError("missing two-mover continuation")
    prior = dict(zip(v.actions, active.p.neural_prior(actor, v), strict=True))
    return max([m for m in safe if m in d.guard.allowed] or safe, key=prior.get)


class Player:
    """One offer per game. State is private to a single match."""

    def __init__(self, base, accept=None, *, extend=False):
        self.base, self.actor = base, base.actor
        self.accept = accept
        self.extend = extend

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        s = state or active.Pending()
        raw, post = self.base.step(own, seat, first, h, s.base)
        if s.used and not s.plan:
            return raw, active.Pending(post, True)
        v = reconstruct(own, seat, first, h)
        old = rotate(raw, seat)
        if s.plan:
            s.plan.validate(v)
            depth = s.plan.remaining
            # Re-evaluate after seeing the actual reply. A third round may
            # now be defensible even when we could not promise it at the root.
            if (
                depth == 2
                and self.extend
                and active.options(active.p.Defence(v), v.actions, 1, True)
            ):
                depth = 3
            if depth != 1:
                move = follow(self.actor, v, old, depth == 3)
            else:
                move = active.p.finish(self.actor, v, old, 1)
            if move != old:
                post = State(warned=s.base.warned, early=s.base.early)
            plan = active.Plan(v, move, 1) if depth == 3 else None
            return rotate(move, seat), active.Pending(post, True, plan)
        if s.base != State() or post != State():
            return raw, active.Pending(post)
        q = propose(self.actor, v, old)
        if not q:
            return raw, active.Pending(post)
        if self.accept and not self.accept(self.actor, v, q):
            return raw, active.Pending(post, True)
        plan = active.Plan(v, q.move, 3 if q.extra else 2)
        return rotate(q.move, seat), active.Pending(post, True, plan)
