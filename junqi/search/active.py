"""Two independent movers against the next two replies, then one round of cover."""

from dataclasses import dataclass, field

import torch

from junqi._engine import keep_active, moves
from junqi.envs.game import BASES, Action, View, reconstruct, rotate
from junqi.search import intercept as p
from junqi.search.advance140 import State
from junqi.search.evidence import combat, turns
from junqi.search.flag_window import windows


def options(d, actions, depth, extra):
    v = d.v
    p.check(v)
    actions = list(actions)
    mask = keep_active(v.board, d.masks, v.quiet, actions, depth, extra)
    return [a for a, ok in zip(actions, mask, strict=True) if ok]


def exposed(v):
    """Superset screen. The last enemy mover could now take one of our three."""
    p.check(v)
    if not v.history or v.quiet >= 65:
        return ()
    targets = {i for i, _ in v.actions}
    k = v.history[-1][2]
    if len(targets) != 3 or v.board[k] >= 0 or k in BASES:
        return ()
    b = list(v.board)
    b[k] = -1
    return tuple(j for _, j in moves(b, 1) if j in targets)


def threats(v, g, targets):
    k = v.history[-1][2]
    occupied = {i for i, x in enumerate(v.board) if x}
    return tuple(
        j
        for j in targets
        if any(
            r <= (1 if turns(k, j, occupied) else 10)
            and combat(r, v.board[j]) in (1, 3)
            for r in g.known[k]
        )
    )


@dataclass(frozen=True)
class Change:
    old: Action
    move: Action
    targets: tuple[int, ...]
    candidates: int


@torch.no_grad()
def propose(actor, v, old):
    watch = exposed(v)
    if not watch or v.board[old[1]]:
        return None
    d = p.Defence(v)
    g = d.guard
    hit = threats(v, g, watch)
    if not hit or g.forced or g.danger or g.probes or options(d, [old], 2, False):
        return None
    quiet = [
        m
        for m in v.actions
        if m != old
        and m in g.allowed
        and m not in g.hangs
        and not v.board[m[1]]
        and m[1] not in BASES
    ]
    pool = options(d, quiet, 2, False)
    if (
        not pool
        or p.blockade.analyze(v, old).can_win
        or windows(v, [old])[old]
        or p.prove(v, g.known)[1]
    ):
        return None
    prior = dict(zip(v.actions, p.neural_prior(actor, v), strict=True))
    for m in sorted(pool, key=prior.get, reverse=True):
        if options(d, [m], 2, True):
            return Change(old, m, hit, len(pool))
    return None


def follow(actor, v, old, remaining):
    if remaining == 1:
        return p.finish(actor, v, old, 1)
    if remaining != 2:
        raise ValueError("invalid mobility horizon")
    d = p.Defence(v)
    if options(d, [old], 1, True):
        return old
    choices = options(d, v.actions, 1, True)
    if not choices:
        raise ValueError("missing common continuation")
    prior = dict(zip(v.actions, p.neural_prior(actor, v), strict=True))
    return max([m for m in choices if m in d.guard.allowed] or choices, key=prior.get)


@dataclass(frozen=True)
class Plan:
    root: View
    move: Action
    remaining: int

    def validate(self, v):
        if (
            v.history[:-2] != self.root.history
            or len(v.history) != len(self.root.history) + 2
            or v.history[-2][:3] != (0, *self.move)
            or v.history[-1][0] != 1
            or p.opening(v) != p.opening(self.root)
        ):
            raise ValueError("stale mobility plan")


@dataclass(frozen=True)
class Pending:
    base: State = field(default_factory=State)
    used: bool = False
    plan: Plan | None = None


class Player:
    """One intervention per game, with any continuation kept in that game."""

    def __init__(self, base, *, proposal=propose, accept=None):
        self.accept = accept
        self.proposal = proposal
        self.base = base
        self.actor = base.actor

    @torch.no_grad()
    def step(self, own, seat, first, events, state=None):
        state = state or Pending()
        a, post = self.base.step(own, seat, first, events, state.base)
        if state.used and not state.plan:
            return a, Pending(post, True)
        v = reconstruct(own, seat, first, events)
        old = rotate(a, seat)
        if state.plan:
            state.plan.validate(v)
            left = state.plan.remaining
            move = follow(self.actor, v, old, left)
            if move != old:
                post = State(warned=state.base.warned, early=state.base.early)
            plan = Plan(v, move, left - 1) if left > 1 else None
            return rotate(move, seat), Pending(post, True, plan)
        if state.base == State() and post == State():
            change = self.proposal(self.actor, v, old)
            if change:
                if self.accept and not self.accept(v, change):
                    return a, Pending(post, True)
                return rotate(change.move, seat), Pending(
                    post, True, Plan(v, change.move, 2)
                )
        return a, Pending(post)
