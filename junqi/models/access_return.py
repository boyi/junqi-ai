"""Terminal advantage of a protected comparison after accounting for contact risk."""

from math import fsum, log1p

import torch

from junqi.models.access import Forecast
from junqi.models.formation import restore_into

FOLDS = 5
WIDTH = 11
MIN_RISK = 0.10


def networks(states):
    if not isinstance(states, list) or len(states) != FOLDS:
        raise ValueError("expected five contact forecasts")
    return [restore_into(Forecast(), state) for state in states]


@torch.no_grad()
def predict(nets, x):
    inputs = torch.tensor(x, dtype=torch.float32)
    return (
        torch.stack([net(inputs).double().softmax(-1) for net in nets]).mean(0).tolist()
    )


def features(x, posterior, direct, rank, prior):
    """Use only quantities present at decision time, never the actual contact."""
    touch = posterior[2] + posterior[3]
    hit = posterior[3]
    return (
        1.0,
        float(direct),
        float(rank == 1 and not direct),
        2 * (x[0] - 0.5),
        float(x[4]),
        float(x[12]),
        2 * (touch - 0.25),
        6 * (hit - 0.06),
        float(x[18]) - 0.9,
        log1p(20 * prior) / 2,
        log1p(20 * x[20]) / 2,
    )


def advantage(weights, features):
    return fsum(w * f for w, f in zip(weights, features, strict=True))


def accept(weights, posterior, z):
    return posterior[3] >= MIN_RISK and (weights is None or advantage(weights, z) > 0.0)
