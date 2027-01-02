"""Calibrated against played replies. Input is frozen before the initial capture."""

from dataclasses import dataclass
from math import exp, fsum, isfinite

from junqi.models.retaliation203 import WIDTH


@dataclass(frozen=True)
class Estimate:
    constant: float
    intercept: float
    weights: tuple[float, ...]

    def __post_init__(self):
        if (
            len(self.weights) != WIDTH
            or not 0 < self.constant < 1
            or not all(isfinite(z) for z in (self.intercept, *self.weights))
        ):
            raise ValueError("invalid reply model")

    def conditional(self, x):
        if len(x) != WIDTH + 1 or not all(isfinite(v) for v in x) or not 0 <= x[0] <= 1:
            raise ValueError("invalid move features")
        z = self.intercept + fsum(
            a * b for a, b in zip(self.weights, x[1:], strict=True)
        )
        return 1 / (1 + exp(-max(-35.0, min(z, 35.0))))

    def probabilities(self, x):
        rate = self.conditional(x)
        return x[0] * self.constant, x[0] * rate

    def delay(self, option):
        from junqi.search.retaliate203 import THRESHOLD

        return self.probabilities(option.features)[1] >= THRESHOLD


def load(row):
    return Estimate(row["constant"], row["intercept"], tuple(row["weights"]))
