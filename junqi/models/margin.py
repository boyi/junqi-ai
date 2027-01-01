"""An antisymmetric move comparison trained on matched belief rollouts."""

from math import fsum

import torch
from torch import nn

WIDTH = 99
STATIC = 81
MARGIN = 0.05
MODES = ("paired", "one", "static", "raw", "mlp")
SEEDS = (1591, 1592, 1593, 1594)


class Comparison(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 24), nn.SiLU(), nn.Linear(24, 1, bias=False)
        )

    def forward(self, z):
        values = self.net(z).squeeze(-1)
        return values[..., 1] - values[..., 0]


class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        self.nets = nn.ModuleList(Comparison() for _ in SEEDS)
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.register_buffer("coeff", torch.zeros(3, WIDTH))

    def normalize(self, x):
        return ((x - self.center) / self.scale).clamp(-5, 5)

    @torch.no_grad()
    def predict(self, features):
        if self.training:
            raise ValueError("freeze judge")
        x = torch.tensor(features, dtype=torch.float32)
        if x.shape != (2, WIDTH) or not torch.isfinite(x).all():
            raise ValueError("expected two finite arms")
        z = self.normalize(x)
        linear = (self.coeff @ (z[1] - z[0])).tolist()
        raw = (x[1, -3] - x[0, -3]).item()
        mlp = fsum(net(z).item() for net in self.nets) / len(self.nets)
        return dict(zip(MODES, (*linear, raw, mlp), strict=True))


def load(weights):
    judge = Judge()
    judge.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float32) for k, v in weights.items()}
    )
    if (
        any(not torch.isfinite(t).all() for t in judge.state_dict().values())
        or (judge.scale <= 0).any()
        or judge.coeff[2, STATIC:].any()
    ):
        raise ValueError("invalid coefficients")
    return judge.eval()
