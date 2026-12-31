"""Choose a cheaper attacker with comparable defence and limited double loss."""

from typing import NamedTuple

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.models import priority, response
from junqi.models.ambush import inputs
from junqi.models.policy import load_actor
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.paired_reply import check
from junqi.search.priority import candidates
from junqi.search.rescue import Defence
from junqi.search.safety import choices

MODES = ("safe", "relative", "geometry", "learned")


class Challenge(NamedTuple):
    move: tuple[int, int]
    safe: bool
    holds: tuple[tuple[bool, ...], tuple[bool, ...]]
    prior: tuple[float, float]
    risk: tuple[float, float]

    def allow(self, mode):
        if mode not in MODES:
            raise ValueError("unknown screen")
        if not self.safe or mode == "safe":
            return self.safe
        before, after = self.holds
        if any(x and not y for x, y in zip(before, after, strict=True)):
            return False
        if mode == "relative":
            return True
        a, b = self.risk if mode == "learned" else self.prior
        return b <= max(0.10, a)


def consider(actor, rankers, nets, v, old):
    check(v)
    pool = candidates(actor, rankers, v, old)
    if not pool:
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return
    alt = max(sorted(pool), key=pool.get)
    pair = [old, alt]
    safe = choices(v, guard=g) - g.losses - g.hangs - g.waste
    holds = [d.check(pair, k, True) for k in (1, 2, 3)]
    rows = inputs(actor, v)
    x = torch.tensor(
        [response.features(rows[m], response.geometry(v, m)) for m in pair],
        dtype=torch.float32,
    )
    return Challenge(
        alt,
        set(pair) <= safe,
        tuple(tuple(m in s for s in holds) for m in pair),
        tuple(x[:, -1].tolist()),
        tuple(response.predict(nets, x).tolist()),
    )


def decide(actor, rankers, nets, v, used):
    check(v)
    p = probabilities(actor, v)
    old = v.actions[p.index(max(p))]
    return old, None if used else consider(actor, rankers, nets, v, old)


def select(v, old, proposal, *, protect=True):
    """Veto proved losses separately from failing to certify a defence."""
    check(v)
    if proposal is None or not proposal.allow("learned"):
        return old
    move = proposal.move
    if protect and not all(proposal.holds[1]):
        d = Defence(v)
        for depth, holds in enumerate(proposal.holds[1], 1):
            if not holds and d.check([move], depth, False):
                return old
    return move


class ResponsePlayer:
    """Store the returned used bit separately for each seat. Reset it on a new game."""

    def __init__(self, base, ranking, weights, *, protect=True):
        self.protect = protect
        self.actor = load_actor(base)
        self.rankers = priority.load(ranking)
        self.nets = response.load(weights)

    def step(self, own, side, first, events, used=False):
        v = reconstruct(own, side, first, events)
        old, q = decide(self.actor, self.rankers, self.nets, v, used)
        selected = select(v, old, q, protect=self.protect)
        return rotate(selected, side), used or q is not None
