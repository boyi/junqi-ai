"""Compare taking an intruder with a quiet move, without access to the true board."""

from dataclasses import dataclass
from math import isfinite

import torch

from junqi.envs.game import Action, reconstruct, rotate
from junqi.models import delta209, pace210
from junqi.search import mine_guard
from junqi.search.advance140 import State
from junqi.search.delta209 import MARGIN
from junqi.search.evidence import combat
from junqi.search.pair209 import canonical
from junqi.search.protect209 import free_take
from junqi.search.rail_escape import free
from junqi.search.reflection import action
from junqi.search.rescue import Defence

ROUTE_MARGIN = 0.05
MODES = ("prior", "route", "filtered")


@dataclass(frozen=True)
class Forecast:
    move: Action
    attack: bool
    prior: float
    route: float
    backed: bool
    protected: bool

    def qualifies(self, mode):
        if mode not in MODES:
            raise ValueError("unknown controller")
        return self.route >= ROUTE_MARGIN if mode == "route" else self.prior >= MARGIN

    def use(self, mode):
        if not self.qualifies(mode) or self.protected:
            return False
        return mode != "filtered" or self.route >= MARGIN or self.backed

    def reflected(self):
        return Forecast(
            action(self.move),
            self.attack,
            self.prior,
            self.route,
            self.backed,
            self.protected,
        )


def backed(pair, d, attack):
    """An attack cannot lose outright, or the skipped attack cannot win outright.

    Trades are deliberately neutral here. This says nothing about subsequent replies.
    """
    i, j = pair.hit
    outcomes = {combat(pair.view.board[i], r) for r in d.guard.known[j]}
    if not outcomes:
        raise ValueError("empty support")
    return (2 if attack else 1) not in outcomes


@torch.no_grad()
def assess(actor, nets, v, old):
    picked = canonical(actor, v, old)
    if not picked:
        return
    pair, ref, flip = picked
    attack = ref == pair.quiet
    sign = 1 if attack else -1
    x = torch.as_tensor(pace210.encode(actor, pair), dtype=torch.float32)[None]
    a = sign * delta209.predict(nets[0], x[:, : delta209.WIDTH]).item()
    b = sign * delta209.predict(nets[1], x).item()
    if not isfinite(a) or not isfinite(b) or (a < MARGIN and b < ROUTE_MARGIN):
        return
    move = pair.other(ref)
    d = Defence(pair.view)
    if not mine_guard.holds(d, move, 3, 24000):
        return
    safe = backed(pair, d, attack)
    keep = not attack and free_take(pair.view, ref)
    return Forecast(action(move) if flip else move, attack, a, b, safe, keep)


class Player:
    """Spend the first qualifying opportunity, including a veto, at most once."""

    def __init__(self, base, nets, mode):
        if mode not in MODES:
            raise ValueError("unknown controller")
        self.mode = mode
        self.nets = nets
        self.base = base
        self.record = None

    def step(self, own, seat, first, h, pending=None):
        args = own, seat, first, h
        raw, post = self.base.step(*args, pending)
        if (
            self.record is not None
            or not free(pending)
            or not isinstance(post, State)
            or not free(post)
        ):
            return raw, post
        v = reconstruct(*args)
        old = rotate(raw, seat)
        offer = assess(self.base.actor, self.nets, v, old)
        if not offer or not offer.qualifies(self.mode):
            return raw, post
        self.record = len(h), old, offer
        if not offer.use(self.mode):
            return raw, post
        return rotate(offer.move, seat), mine_guard.Pending(post, v, offer.move, 2)
