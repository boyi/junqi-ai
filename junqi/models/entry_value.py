"""Joint predictions for clearing a flag approach or spending one turn elsewhere."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Forecast:
    attack: float
    wait: float
    clear: float
    lost: float
    attack_flag: float
    wait_flag: float

    @property
    def gap(self):
        return self.attack - self.wait


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(54, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 6)
        )

    def forward(self, x):
        y = self.layers(x).sigmoid()
        # The engineer can only be recaptured after a successful clearance.
        return torch.cat((y[:, :3], y[:, 2:3] * y[:, 3:4], y[:, 4:]), dim=1)

    @torch.no_grad()
    def forecast(self, x):
        return Forecast(*self(torch.tensor([x], dtype=torch.float32))[0].tolist())

    def accept(self, x):
        return self.forecast(x).gap > 0


def load(path):
    net = Model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.eval()
