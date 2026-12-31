"""Experimental priority player. Keep one decision bit per seat and game."""

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.models.policy import load_actor
from junqi.models.priority import load
from junqi.search.paired_reply import check
from junqi.search.priority import compare, retry
from junqi.search.priority_flank import adjusted


def choose(actor, nets, v, used, *, flank=False):
    check(v)
    prior = neural_prior(actor, v)
    p = actor.search.refine(actor, v, prior.copy())
    old = v.actions[p.index(max(p))]
    if used:
        return old, True
    proposal = compare(actor, nets, v, old)
    if not proposal:
        return old, False
    if proposal.warning:
        return old, True
    selected, _ = retry(actor, v, old, proposal, proposal.share, prior)
    if flank:
        selected, _ = adjusted(actor, v, old, proposal, selected)
    return selected, True


class PriorityPlayer:
    def __init__(self, base, weights, *, flank=False):
        self.actor = load_actor(base)
        self.nets = load(weights)
        self.flank = flank

    def step(self, own, side, first, events, used=False):
        v = reconstruct(own, side, first, events)
        move, spent = choose(self.actor, self.nets, v, used, flank=self.flank)
        return rotate(move, side), spent
