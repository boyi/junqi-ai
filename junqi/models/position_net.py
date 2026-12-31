"""Estimate the final score and expected officer casualties over the next 16 plies."""

import torch
from torch import nn

from junqi.models.position_value import BASIC, WIDTH

SIZES = {"basic": BASIC, "contact": WIDTH}
SEEDS = (1021, 1031, 1033)


class PositionNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.body = nn.Sequential(
            nn.Linear(width, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        z = x[..., : len(self.mean)]
        return self.body(((z - self.mean) / self.scale).clamp(-6, 6))


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("version") != "102" or set(saved["nets"]) != set(SIZES):
        raise ValueError("unexpected value checkpoint")
    models = {}
    with torch.random.fork_rng(devices=[]):
        for name, width in SIZES.items():
            states = saved["nets"][name]
            if len(states) != len(SEEDS):
                raise ValueError("incomplete ensemble")
            models[name] = []
            for weights in states:
                net = PositionNet(width)
                net.load_state_dict(weights)
                if (net.scale < 0.1).any() or not all(
                    torch.isfinite(w).all() for w in net.state_dict().values()
                ):
                    raise ValueError("invalid value weights")
                models[name].append(net.requires_grad_(False).eval())
    return models


@torch.no_grad()
def predict(nets, x):
    if x.ndim != 2 or x.shape[1] != WIDTH or not torch.isfinite(x).all():
        raise ValueError("invalid position features")
    y = torch.stack([net(x) for net in nets])
    return y[:, :, 0].sigmoid(), y[:, :, 1].clamp(max=2).exp()
