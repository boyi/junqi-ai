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
        return dict(
            zip((rotate(a, side) for a in v.actions), probabilities(self.actor, v))
        )

    def choose(self, own, side, first, events):
        weights = self.distribution(own, side, first, events)
        return max(weights, key=weights.get)


class SeriesPlayer(Player):
    """One explicit match series with one opponent. Never shared by a web service."""

    def __init__(self, path):
        super().__init__(path)
        if not hasattr(getattr(self.actor, "search", None), "habit"):
            raise ValueError("series play requires an adaptive formation model")

    def reset(self):
        """Call before meeting a different opponent."""
        from junqi.search.habits import Habit

        self.actor.search.habit = Habit()

    def finish_game(self, own, side, first, events):
        """Call once per completed game with the same inputs as distribution.

        Do not pass the postgame revelation of enemy ranks. Only the updated
        distribution over style is retained, not the game or any user ID.
        """
        from junqi.search.habits import record

        search = self.actor.search
        search.habit = record(search.formation, search.habit, own, side, first, events)
