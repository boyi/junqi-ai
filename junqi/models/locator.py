"""A single shared probability budget for the enemy commander."""

import torch
from torch import nn

from junqi.models.commander import WIDTH


def prior(rows):
    """061's commander column, normalized across feasible original squares."""
    return (
        rows[:, :, 1].clamp_min(1e-7).log().masked_fill(rows[:, :, 0] == 0, -torch.inf)
    )


class Locator(nn.Module):
    def __init__(self, temperature_only=False):
        super().__init__()
        self.power = nn.Parameter(torch.tensor(1.0))
        self.encode = None
        if not temperature_only:
            self.encode = nn.Sequential(
                nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
            )
            self.adjust = nn.Sequential(nn.Linear(72, 24), nn.SiLU(), nn.Linear(24, 1))
            nn.init.zeros_(self.adjust[-1].weight)
            nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, rows):
        base = prior(rows)
        if self.encode is None:
            return (
                rows[:, :, 1].clamp_min(1e-7).log() * self.power.clamp(0.1, 3)
            ).masked_fill(rows[:, :, 0] == 0, -torch.inf)
        h = self.encode(rows)
        common = h.mean(1, keepdim=True)
        likely = base.softmax(1).unsqueeze(1).bmm(h)
        x = torch.cat((h, common.expand_as(h), likely.expand_as(h)), dim=-1)
        offset = self.adjust(x).squeeze(-1).clamp(-8, 8)
        # Multiply finite log-probabilities before masking to avoid
        # undefined gradients for eliminated tokens.
        return (
            rows[:, :, 1].clamp_min(1e-7).log() * self.power.clamp(0.1, 3) + offset
        ).masked_fill(rows[:, :, 0] == 0, -torch.inf)


def load(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["width"] != WIDTH or set(payload["models"]) != {"scale", "track"}:
        raise ValueError("incompatible locator")
    output = {}
    with torch.random.fork_rng(devices=[]):
        for mode, states in payload["models"].items():
            if not states:
                raise ValueError("missing estimator")
            nets = []
            for state in states:
                net = Locator(mode == "scale")
                if not all(
                    w.is_floating_point() and torch.isfinite(w).all()
                    for w in state.values()
                ):
                    raise ValueError("invalid weights")
                net.load_state_dict(state)
                nets.append(net.eval().requires_grad_(False))
            output[mode] = nets
    return output


@torch.no_grad()
def predict(models, rows):
    if (
        rows.ndim != 3
        or rows.shape[1:] != (25, WIDTH)
        or not torch.isfinite(rows).all()
        or not ((rows[:, :, 0] == 1) | (rows[:, :, 0] == 0)).all()
        or (rows[:, :, 0].sum(1) == 0).any()
        or not ((rows[:, :, 1] >= 0) & (rows[:, :, 1] <= 1)).all()
    ):
        raise ValueError("invalid commander support")
    return torch.stack([net(rows).softmax(1) for net in models]).mean(0)
