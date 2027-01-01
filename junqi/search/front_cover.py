"""Decline one exposed attack across the front line, with no plans carried over."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import CAMPS, Action, reconstruct, rotate
from junqi.models.riposte import predict
from junqi.search import advance140, handoff, pursuit, riposte
from junqi.search.clean_capture import conceded
from junqi.search.guard import after
from junqi.search.paired_reply import check

FRONT = ((30, 25), (32, 27), (34, 29))
THRESHOLD = 0.60


@dataclass(frozen=True)
class Offer:
    attack: Action
    camp: Action
    risk: float


def eligible(board, moved, m):
    return m in FRONT and riposte.valid(board, m) and not moved[m[1]]


def routes(v, m):
    """Retain the ability to contest the vacated station if the target follows."""
    check(v)
    return sorted(
        a
        for a in v.actions
        if a[0] == m[0]
        and a[1] in CAMPS
        and not v.board[a[1]]
        and (a[1], a[0]) in moves(after(list(v.board), *a), 0)
    )


@torch.no_grad()
def offer(base, model, v, m):
    check(v)
    if m not in v.actions:
        raise ValueError("illegal attack")
    if v.quiet >= 60 or not eligible(v.board, v.moved, m):
        return
    options = routes(v, m)
    if not options:
        return
    x, g = riposte.features(base.actor.search, v, m)
    if g.probes or g.forced or g.danger:
        return
    risk = predict(model, x)
    if risk < THRESHOLD:
        return
    options = [a for a in options if not conceded(g, a)]
    if not options:
        return
    safe = pursuit.screen(v, m, options, require_three=True)
    if not safe:
        return
    if len(safe) == 1:
        move = next(iter(safe))
    else:
        prior = dict(zip(v.actions, neural_prior(base.actor, v), strict=True))
        move = min(safe, key=lambda a: (-prior[a], a))
    return Offer(m, move, risk)


class Player:
    def __init__(self, base, model):
        self.base, self.model = base, model

    def change(self, v, q):
        return q.camp

    @torch.no_grad()
    def step(self, own, seat, first, events, pending=None):
        before = pending or handoff.State()
        m, post = self.base.step(own, seat, first, events, before.base)
        if (
            not before.decided
            and before.base == post == advance140.State()
            and rotate(m, seat) in FRONT
        ):
            v = reconstruct(own, seat, first, events)
            q = offer(self.base, self.model, v, rotate(m, seat))
            if q:
                return rotate(self.change(v, q), seat), handoff.State(decided=True)
        return m, handoff.State(post, before.decided)
