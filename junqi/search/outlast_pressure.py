"""Predict quiet replies leaving no certified way to retain two movers."""

from dataclasses import dataclass

import torch

from junqi.envs.game import reconstruct
from junqi.models import outlast as value
from junqi.search import active
from junqi.search.escape_plan import event


@dataclass(frozen=True)
class Pressure:
    replies: tuple
    mass: float


def next_view(v, move, reply):
    # Both events are quiet. Replaying the reply lets public evidence
    # constrain the mover (in particular after a railway turn).
    h = list(map(event, v.history))
    h.extend([(0, *move, 0, -1, -1), (1, *reply, 0, -1, -1)])
    return reconstruct(active.p.opening(v), 0, h[0][0], h)


@torch.no_grad()
def forecast(actor, net, v, q):
    active.p.check(v)
    b, actions, weights = value.contacts(actor, net, v, q)
    replies = []
    mass = 0.0
    for m, w in zip(actions, weights.sum(1).tolist(), strict=True):
        if b[m[1]]:
            continue
        u = next_view(v, q.old, m)
        if not active.options(active.p.Defence(u), u.actions, 1, False):
            replies.append(m)
            mass += w
    return Pressure(tuple(replies), mass)


def intervene(x, mass):
    # Keep the existing quarter-probability threshold, now including
    # quiet moves. A negative paired rollout can veto a costly rescue.
    return x[0] + mass >= 0.25 and x[1] >= -value.MARGIN


@dataclass
class Gate:
    net: object

    def __call__(self, actor, v, q):
        x = value.encode(actor, self.net, v, q)
        return intervene(x, forecast(actor, self.net, v, q).mass)
