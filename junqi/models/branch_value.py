"""Estimate two expected returns under the same public distribution of outcomes."""

from pathlib import Path

import torch
from torch import nn

WIDTH = 64
CATEGORIES = ("mine", "other_failure", "recaptured", "survived")
MODES = ("direct", "conditioned", "paired")


def network(width):
    return nn.Sequential(
        nn.Linear(WIDTH, 40),
        nn.SiLU(),
        nn.Linear(40, 24),
        nn.SiLU(),
        nn.Linear(24, width),
    )


class Outcomes(nn.Module):
    """Use original games only for frequencies, never the artificial swaps."""

    def __init__(self):
        super().__init__()
        self.head = network(4)

    def forward(self, x):
        scores = self.head(x)
        # Feature 58 means there is no legal reply which removes the officer.
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask[:, 2] = x[:, 58].bool()
        return scores.masked_fill(mask, -torch.inf)


class Values(nn.Module):
    def __init__(self, conditioned=True):
        super().__init__()
        self.head = network(8 if conditioned else 2)

    def forward(self, x):
        return self.head(x).sigmoid().reshape(len(x), -1, 2)


class Forecast(nn.Module):
    def __init__(self, outcomes, values):
        super().__init__()
        self.outcomes = outcomes
        self.values = values

    def forward(self, x):
        p = self.outcomes(x).softmax(-1)
        v = self.values(x)
        return v[:, 0] if v.shape[1] == 1 else (p.unsqueeze(2) * v).sum(1)

    @torch.no_grad()
    def estimate(self, features):
        x = torch.tensor([features], dtype=torch.float32)
        attack, wait = self(x)[0].tolist()
        return attack, wait


def load(folder: Path):
    def restore(net, name):
        state = torch.load(folder / f"{name}.pt", weights_only=True, map_location="cpu")
        net.load_state_dict(state)
        return net.eval()

    outcomes = restore(Outcomes(), "outcomes")
    return {
        k: Forecast(outcomes, restore(Values(k != "direct"), k)).eval() for k in MODES
    }
