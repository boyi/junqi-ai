"""Frozen quiet-move evaluator. The difference heads are antisymmetric."""

import torch
from torch import nn

WIDTH = 79
SEEDS = (1581, 1582, 1583, 1584)
MODES = ("value", "direct", "adjusted", "agree")
MARGIN = 0.03


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 48),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(48, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Prices(nn.Module):
    def __init__(self):
        super().__init__()
        self.models = nn.ModuleList(Value() for _ in SEEDS)
        for key in ("center", "scale", "direct", "residual"):
            self.register_buffer(key, torch.zeros(WIDTH))

    def standard(self, x):
        return ((x - self.center) / self.scale).clamp(-5.0, 5.0)

    def estimate(self, z):
        return torch.stack([m(z).sigmoid() for m in self.models]).mean(0)

    def forward(self, x):
        if x.shape[-2:] != (2, WIDTH) or not torch.isfinite(x).all():
            raise ValueError("expected two finite feature vectors")
        z = self.standard(x)
        a, b = z.unbind(-2)
        old, new = self.estimate(z).unbind(-1)
        value = new - old
        direct = (b - a) @ self.direct
        adjusted = value + (b - a) @ self.residual
        return torch.stack([value, direct, adjusted], -1)

    @torch.no_grad()
    def votes(self, features):
        if self.training:
            raise ValueError("freeze evaluator first")
        d = self(torch.tensor(features, dtype=torch.float32))
        if d.shape != (3,) or not torch.isfinite(d).all():
            raise ValueError("invalid prediction")
        return tuple(d.tolist())


def accepts(scores, mode):
    value, direct, adjusted = scores
    if mode == "agree":
        return min(value, direct, adjusted) > MARGIN
    return scores[MODES.index(mode)] > MARGIN


def load(weights):
    model = Prices()
    model.load_state_dict(
        {k: torch.tensor(x, dtype=torch.float32) for k, x in weights.items()}
    )
    if (model.scale <= 0).any() or any(
        not torch.isfinite(t).all() for t in model.state_dict().values()
    ):
        raise ValueError("invalid weights")
    return model.eval()
