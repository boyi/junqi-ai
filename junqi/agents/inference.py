"""Deployment API. Absolute coordinates in and out, own setup only."""

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.models.policy import encode, load_actor


@torch.no_grad()
def neural_prior(actor, v):
    x = encode(
        [v],
        actor.encoder.history is not None,
        tactical=actor.prior is not None,
        informed=actor.informed,
    ).on(next(actor.parameters()).device)
    return actor(x).softmax(1)[0].tolist()


@torch.no_grad()
def probabilities(actor, v):
    prior = neural_prior(actor, v)
    return actor.search.refine(actor, v, prior) if hasattr(actor, "search") else prior


class Player:
    def __init__(self, path):
        self.actor = load_actor(path)

    def distribution(self, own, side, first, events):
        v = reconstruct(own, side, first, events)
        return dict(zip((rotate(a, side) for a in v.actions), probabilities(self.actor, v)))

    def choose(self, own, side, first, events):
        weights = self.distribution(own, side, first, events)
        return max(weights, key=weights.get)
