"""Isolate the contribution of the four sampled short rollouts to a 191 decision."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import exp

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, reconstruct, rotate
from junqi.search.advance140 import State
from junqi.search.horizon import permit
from junqi.search.rescue import Defence


@dataclass(frozen=True)
class Reversal:
    prior: Action
    search: Action
    probability: float
    alternative: float
    before: float
    after: float
    prior_q: float
    search_q: float
    reinforced: bool = False


def reversal(v, raw, guarded, weights, q):
    """All three earlier rankings agree. Only undo a strict, confident reversal."""
    actions = v.actions
    a = max(weights, key=weights.get)
    if (
        a not in q
        or weights[a] <= 0
        or any(weights[b] >= weights[a] for b in actions if b != a)
    ):
        return
    i = actions.index(a)
    if raw[i] < 0.4 or any(
        j != i and (raw[j] >= raw[i] or guarded[j] >= guarded[i])
        for j in range(len(actions))
    ):
        return
    mean = sum(q.values()) / len(q)
    score = {m: weights[m] * exp(7 * (q[m] - mean)) for m in q}
    b = max(score, key=score.get)
    if b == a or any(score[m] >= score[b] for m in q if m != b):
        return
    return Reversal(
        a,
        b,
        raw[i],
        raw[actions.index(b)],
        weights[a] / sum(weights.values()),
        score[b] / sum(score.values()),
        q[a],
        q[b],
    )


def idle(plan):
    return plan is None or (
        isinstance(plan, State) and plan.promise is None and plan.base is None
    )


class Player:
    """Use a dedicated 191 instance. Only the current outer decision can be changed."""

    def __init__(self, base):
        search = base.actor.search
        if search.root_adjustment is not None or not search.coverage or search.resample:
            raise ValueError("expected a fresh 191 search")
        self.base = base
        self._request = ContextVar("root_comparison", default=None)
        search.root_adjustment = self._adjust

    def _adjust(self, actor, v, guarded, weights, q):
        request = self._request.get()
        if request is None or request[0] != v:
            return q
        _, changes, apply = request
        r = reversal(v, neural_prior(actor, v), guarded, weights, q)
        changes.append(r)
        if r is None or not apply:
            return q
        # First remove the contribution of the short evaluator. In a separate
        # arm, measure the residual veto by giving the preferred move the
        # maximum possible contrast. Both pass through the entire pipeline.
        if apply == 2:
            return {m: float(m == r.prior) for m in q}
        return dict.fromkeys(q, 0.5)

    def _ask(self, v, args, apply):
        calls = []
        token = self._request.set((v, calls, apply))
        try:
            return self.base.step(*args), calls
        finally:
            self._request.reset(token)

    @torch.no_grad()
    def compare(self, own, seat, first, h, pending=None):
        args = own, seat, first, h, pending
        if len(h) < 30 or not idle(pending):
            old = self.base.step(*args)
            return old, old, None
        v = reconstruct(own, seat, first, h)
        old, calls = self._ask(v, args, False)
        if len(calls) == 1 and calls[0] and idle(old[1]):
            r = calls[0]
            if rotate(old[0], seat) == r.search and permit(
                v, Defence(v).guard, (r.search, r.prior)
            ):
                for mode in (1, 2):
                    new, checks = self._ask(v, args, mode)
                    if checks != calls or new[1] != old[1]:
                        break
                    if rotate(new[0], seat) == r.prior:
                        return old, new, replace(r, reinforced=mode == 2)
                    if new != old:
                        break
        return old, old, None

    def step(self, own, seat, first, h, pending=None):
        return self.compare(own, seat, first, h, pending)[1]
