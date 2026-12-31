"""Deploy the frozen TACTIC-140 early policy without shared game state."""

from dataclasses import dataclass

import torch

from junqi.envs.game import Action, View, reconstruct, rotate
from junqi.search import intercept, reserve


@dataclass(frozen=True)
class Promise:
    root: View
    move: Action
    plan: intercept.Plan | reserve.Plan | None = None

    def depth(self, v):
        if (
            len(self.root.history) + 2 != len(v.history)
            or v.history[:-2] != self.root.history
            or v.history[-2][:3] != (0, *self.move)
            or v.history[-1][0] != 1
            or intercept.opening(v) != intercept.opening(self.root)
        ):
            raise ValueError("different defence history")
        return self.plan.remaining(v.history[-1]) if self.plan else 1


@dataclass(frozen=True)
class State:
    base: object = None
    promise: Promise | None = None
    warned: bool = False
    early: bool = False


class AdvancePlayer:
    """The service shares weights. Match.pending owns both layers of plans."""

    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    @torch.no_grad()
    def step(self, own, side, first, events, pending=None):
        state = pending or State()
        a, post = self.base.step(own, side, first, events, state.base)
        v = reconstruct(own, side, first, events)
        old = rotate(a, side)
        move = old
        promise = None
        if state.promise:
            depth = state.promise.depth(v)
            move = intercept.finish(self.actor, v, old, depth)
            if move != old:
                # Neither a previous plan nor its continuation matches
                # the history after a different move was played.
                post = None
            if depth == 2:
                promise = Promise(v, move)
        elif state.base is None and post is None:
            attack = intercept.propose(self.actor, v, old, prefer_safe=True)
            if attack:
                guard = Promise(v, attack.move, attack)
                return rotate(attack.move, side), State(post, guard, True, state.early)
            if state.warned:
                escape = intercept.escape(v, old)
                if escape:
                    return rotate(escape, side), State(post, None, True, state.early)

        early = state.early
        # First intervention only on a live continuation. Later proposals
        # must also strictly shrink the set of uncovered public replies.
        if (state.promise or early) and state.base is None and post is None:
            plan = reserve.propose(self.actor, v, move, state.warned)
            if plan and plan.strict():
                move = plan.move
                promise = Promise(v, move, plan)
                early = True
        return rotate(move, side), State(post, promise, state.warned, early)
