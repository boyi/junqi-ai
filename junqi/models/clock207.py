"""Paired terminal-only and short-horizon auxiliary training runs."""

import torch
from torch import nn

WIDTH = 101
SEEDS = (20701, 20702, 20703, 20704)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.layers = nn.Sequential(
            nn.Linear(WIDTH, 96),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(48, 8),
        )

    def forward(self, x):
        return self.layers(((x - self.mean) / self.scale).clamp(-6, 6))


def read(path):
    runs = torch.load(path, map_location="cpu", weights_only=True)
    if len(runs) != len(SEEDS):
        raise ValueError("incomplete ensemble")
    models = []
    for state in runs:
        model = Network()
        model.load_state_dict(state)
        models.append(model.eval())
    return models


@torch.inference_mode()
def predict(models, rows):
    x = torch.as_tensor(rows, dtype=torch.float32)
    if (
        x.ndim != 2
        or x.shape[1] != WIDTH
        or not models
        or any(n.training for n in models)
    ):
        raise ValueError("bad inference context")
    raw = torch.stack([model(x) for model in models])
    return raw[:, :, :3].softmax(-1), raw[:, :, 3:].softmax(-1)
