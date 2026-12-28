"""One observation per previous game. No referee labels or shared player registry."""

from dataclasses import dataclass
from math import fsum, isfinite

from junqi.models.army import features, transcript
from junqi.models.formation import distribution
from junqi.search.evidence import Evidence
from junqi.search.joint import SHIELD

# Discrete uniform prior on an opponent's rate of shielding all three entrances.
RATES = tuple((i + 0.5) / 25 for i in range(25))
UNIFORM = (1 / len(RATES),) * len(RATES)
RESET = 1 / 8


@dataclass(frozen=True)
class Habit:
    weights: tuple[float, ...] = UNIFORM

    def __post_init__(self):
        if (
            not isinstance(self.weights, tuple)
            or len(self.weights) != len(RATES)
            or any(not isfinite(w) or w < 0 for w in self.weights)
            or abs(fsum(self.weights) - 1) > 1e-9
        ):
            raise ValueError("invalid prior weights")

    @property
    def rate(self):
        return fsum(w * p for w, p in zip(self.weights, RATES, strict=True))

    def update(self, mass):
        """Bayes update then a small chance of an independent style next game.

        Training drew 0, 1, 2, 3 guarded approaches uniformly. Therefore the
        likelihood ratio of three guards to all others is 3 * mass / (1 - mass).
        Work without division so that both hard exclusions are valid inputs.
        """
        if not isfinite(mass) or not 0 <= mass <= 1:
            raise ValueError("invalid shield probability")
        if mass == 0.25:
            return self
        w = [
            old * (p * 3 * mass + (1 - p) * (1 - mass))
            for p, old in zip(RATES, self.weights, strict=True)
        ]
        total = fsum(w)
        return Habit(tuple((1 - RESET) * x / total + RESET / len(w) for x in w))


def forecast(net, v, ev, habit):
    """Replace the training prior, preserving all forbidden placements."""
    q = distribution(net, v, ev, encode=features)
    rate = habit.rate
    p = q * (1 + (3 * rate / (1 - rate) - 1) * SHIELD.double())
    return p / p.sum()


def record(net, habit, own, side, first, events):
    """Consume just the observer's own setup and the completed public transcript."""
    v = transcript(own, side, first, events)
    if not v.history:
        return habit
    q = distribution(net, v, Evidence(v.history), encode=features)
    mass = float(q @ SHIELD.double())
    return habit.update(round(mass, 6))
