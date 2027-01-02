"""Consider an immediate capture only before leaving an unidentified HQ for another."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models import flag_cover, flag_signal
from junqi.models import headquarters as hq
from junqi.search.advance140 import State
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import opening

CROSS = ((6, 8), (8, 6))


@dataclass(frozen=True)
class Forecast:
    move: tuple
    layout: float
    replies: float

    @property
    def agree(self):
        return min(self.layout, self.replies) > 0.5


def first(v):
    # Only invoked on a possible switch. No mutable player state or match ID.
    events = flag_signal.public(v)
    if not events:
        return True
    mem = Memory(private_setup(opening(v), 0), 0, events[0][0])
    for e in events:
        if (
            not e[0]
            and any(mem.board[k] > 0 for k in (0, 2, 4, 6, 8))
            and any(j in hq.HQ for _, j in mem.decision().actions)
        ):
            return False
        mem.push(e)
    return True


def allowed(v, old, move):
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    if (
        g.forced
        or g.danger
        or terminal_moves(v, g)[0]
        or not all(12 in g.known[h] for h in hq.HQ)
    ):
        return False
    if move not in g.probes or not {old, move} <= choices(v, guard=g):
        return False
    defence = Defence(v, g)
    for depth in (1, 2, 3):
        if defence.check([move], depth, False):
            return False
        if defence.check([old], depth, True) and not defence.check([move], depth, True):
            return False
    return True


@torch.no_grad()
def forecast(actor, models, v, old):
    check(v)
    if old not in CROSS or v.board[old[1]] or any(v.board[h] != -13 for h in hq.HQ):
        return None
    move = old[0], old[0] - 5
    if (
        old not in v.actions
        or move not in v.actions
        or not first(v)
        or not allowed(v, old, move)
    ):
        return None
    model, cover = models
    static = flag_cover.probability(
        cover, hq.inputs(actor.search, v), *flag_cover.features(v)
    )
    behavior = model.left(flag_signal.inverse(actor, v))
    if move[1] == 3:
        static, behavior = 1 - static, 1 - behavior
    return Forecast(move, static, behavior)


def load(root):
    folder = Path(root) / "configs"
    return parse(
        (folder / "signal187.json").read_bytes(),
        (folder / "cover186.json").read_bytes(),
    )


def parse(signal, cover):
    model = json.loads(signal)
    cover = json.loads(cover)
    return hq.Model(tuple(model["signal"]["weights"])), cover


class Player:
    """Share immutable weights. Pass all pending 184 plans through unmodified."""

    def __init__(self, base, models):
        self.base = base
        self.actor = base.actor
        self.models = models

    def step(self, own, seat, first, events, pending=None):
        m, post = self.base.step(own, seat, first, events, pending)
        old = rotate(m, seat)
        if old in CROSS and pending in (None, State()) and post == State():
            v = reconstruct(own, seat, first, events)
            pred = forecast(self.actor, self.models, v, old)
            if pred and pred.agree:
                return rotate(pred.move, seat), post
        return m, post
