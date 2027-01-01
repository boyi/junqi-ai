"""Reconsider the officer's own attack after seeing the actual public reply."""

from dataclasses import dataclass
from math import fsum

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, reconstruct, rotate
from junqi.models.engagement import posterior
from junqi.search import advance140, ledger, margin, pursuit
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.guard import Guard, entrances

LIMIT = 0.60


@dataclass(frozen=True)
class Offer:
    old: Action
    new: Action
    probability: float


def eligible(v, m):
    i, j = m
    return (
        len(v.history) >= 8
        and v.quiet < 60
        and 5 <= v.board[i] <= 9
        and v.board[j] == -13
    )


def crash_risk(rank, options, row):
    """Only an outright failed attack. Neither side wins a mutual exchange."""
    if not options or not 5 <= rank <= 9:
        raise ValueError("invalid officer battle")
    bad = {r for r in options if combat(rank, r) == 2}
    total = fsum(row[r - 1] for r in options)
    if total <= 0:
        return len(bad) / len(options)
    return fsum(row[r - 1] for r in bad) / total


@torch.no_grad()
def propose(actor, v, m):
    ledger.check(v)
    if m not in v.actions:
        raise ValueError("illegal move")
    if not eligible(v, m):
        return
    i, j = m
    e = Evidence(v.history, stable_sampling=True)
    g = Guard(v, e)
    if g.forced or g.danger or g.probes:
        return
    pred = posterior(actor.search, v, e, actor.search.distribution(e, v.history))
    risk = crash_risk(v.board[i], g.known[j], pred[ORIGINS.index(e.at[j])].tolist())
    if risk < LIMIT:
        return
    ranges = margin.forecast(actor, v, e, g, whole=True)
    pool = [
        a
        for a in v.actions
        if a[0] == i
        and not v.board[a[1]]
        and a[1] not in BASES
        and a in g.allowed
        and not margin.exposed(g, ranges, a, only=a[1])
    ]
    if not pool:
        return
    priors = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    candidates = sorted(pool, key=priors.get, reverse=True)[:4]
    safe = pursuit.screen(v, m, candidates)
    for a in candidates:
        if a in safe:
            return Offer(m, a, risk)


def advance(v, m):
    """Could this move survive and attack a possible flag square next turn?"""
    i, j = m
    known = Guard(v, Evidence(v.history)).known
    return any(j in entrances(hq) and 12 in known.get(hq, ()) for hq in (1, 3)) and any(
        combat(v.board[i], r) == 1 for r in known[j]
    )


def protect(v, q, delta):
    return not advance(v, q.old) and delta[ledger.DEPTHS.index(3)][1] >= -0.05


class Player:
    """Test one available alternative per game. Never interrupt an existing plan."""

    def __init__(self, base, models=None):
        self.models = models
        self.actor, self.base = base.actor, base

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        state = state or margin.State(advance140.State())
        raw, post = self.base.step(own, seat, first, h, state.base)
        if state.used:
            return raw, margin.State(post, True)
        v = reconstruct(own, seat, first, h)
        offer = propose(self.actor, v, rotate(raw, seat))
        if offer and state.base == post == advance140.State():
            if self.models is not None:
                _, _, x = ledger.simulate(self.base, self.models, v, offer)
                if not protect(v, offer, ledger.reduce_pairs(x)):
                    return raw, margin.State(post, True)
            raw = rotate(offer.new, seat)
        return raw, margin.State(post, offer is not None)
