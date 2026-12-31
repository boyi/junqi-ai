"""Residual joint distribution for the offered rank and available backing rank."""

import torch
from torch import nn

from junqi.models.ambush import WIDTH

SEEDS = (10417, 10431, 10453)


def independent(x):
    return x[:, :10, None] * x[:, None, 10:21]


def prior(x):
    # Each side has only one commander and one army chief. Other dependencies
    # (including captured pieces) are approximate, not a proof of legality.
    p = independent(x)
    p[:, 7, 8] = 0
    p[:, 8, 9] = 0
    return p.clamp_min(1e-20).log().masked_fill(p == 0, -torch.inf)


class Ambush(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 10 + 11 + 110),
        )

    def forward(self, x):
        a, b, c = self.net((x - self.mean) / self.scale).split([10, 11, 110], 1)
        delta = a[:, :, None] + b[:, None, :] + c.reshape(-1, 10, 11)
        return (prior(x) + delta.clamp(-7, 7)).flatten(1)


@torch.no_grad()
def predict(nets, x):
    if not nets or x.ndim != 2 or x.shape[1] != WIDTH or not torch.isfinite(x).all():
        raise ValueError("invalid input")
    out = torch.stack([net(x).softmax(1) for net in nets]).mean(0)
    if not torch.isfinite(out).all():
        raise ValueError("empty joint support")
    return out.reshape(-1, 10, 11)


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("version") != "104" or len(data["states"]) != len(SEEDS):
        raise ValueError("invalid ambush ensemble")
    result = []
    with torch.random.fork_rng(devices=[]):
        for state in data["states"]:
            net = Ambush()
            net.load_state_dict(state)
            if (net.scale < 0.05).any() or any(
                not torch.isfinite(w).all() for w in net.state_dict().values()
            ):
                raise ValueError("invalid ensemble weights")
            result.append(net.eval())
    return result
