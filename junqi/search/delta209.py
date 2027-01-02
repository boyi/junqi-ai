"""A single plan-preserving intervention informed by paired terminal outcomes."""

from dataclasses import dataclass
from math import isfinite
from zlib import crc32

import torch

from junqi.envs.game import Action, reconstruct, rotate
from junqi.models import delta209 as model
from junqi.models.flag_signal import draws
from junqi.search import mine_guard
from junqi.search.advance140 import State
from junqi.search.pair209 import canonical
from junqi.search.rail_escape import free
from junqi.search.reflection import action
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from junqi.training.branches import finish

MARGIN = 0.025
VERIFY = 0.125


@dataclass(frozen=True)
class Decision:
    move: Action
    attack: bool
    gain: float
    check_gain: float

    def accepts(self, confirm):
        return not confirm or self.check_gain >= VERIFY

    def reflected(self):
        return Decision(action(self.move), self.attack, self.gain, self.check_gain)


@torch.no_grad()
def replay(actor, pair):
    """Distinct random stream. Each of 12 root assignments is shared by both actions."""
    v = pair.view
    tag = crc32(str((v.board, v.history)).encode(), 20902)
    sims = []
    for b in draws(v, 12, tag):
        for m in (pair.hit, pair.quiet):
            s = Simulation(b, v.history)
            if s.decision() != v:
                raise ValueError("different private information")
            s.move(m)
            sims.append(s)
    scores = finish(actor, sims)
    return (sum(scores[::2]) - sum(scores[1::2])) / 12


@torch.no_grad()
def score(actor, nets, pair):
    x = torch.tensor([model.encode(actor, pair)], dtype=torch.float32)
    return model.predict(nets, x).item()


def propose(actor, nets, v, old):
    picked = canonical(actor, v, old)
    if not picked:
        return
    pair, base, flip = picked
    attack = base == pair.quiet
    sign = 1 if attack else -1
    gain = sign * score(actor, nets, pair)
    if not isfinite(gain) or gain < MARGIN:
        return
    move = pair.other(base)
    if not mine_guard.holds(Defence(pair.view), move, 3, 24000):
        return
    empirical = sign * replay(actor, pair)
    if not isfinite(empirical):
        return
    return Decision(action(move) if flip else move, attack, gain, empirical)


class Player:
    def __init__(self, base, nets, *, confirm=True):
        self.confirm = confirm
        self.base = base
        self.nets = nets
        self.change = None

    def step(self, own, seat, first, h, pending=None):
        args = own, seat, first, h
        raw, post = self.base.step(*args, pending)
        if (
            self.change
            or not free(pending)
            or not isinstance(post, State)
            or not free(post)
        ):
            return raw, post
        v = reconstruct(*args)
        old = rotate(raw, seat)
        offer = propose(self.base.actor, self.nets, v, old)
        if not offer or not offer.accepts(self.confirm):
            return raw, post
        self.change = len(h), old, offer
        return rotate(offer.move, seat), mine_guard.Pending(post, v, offer.move, 2)
