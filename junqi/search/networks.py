"""A public-evidence identity model and a value model for sampled positions."""

import torch
from torch import nn


class Ranks(nn.Module):
    def __init__(self):
        super().__init__()
        self.origin = nn.Embedding(30, 8)
        self.cell = nn.Embedding(61, 8)
        self.local = nn.Sequential(nn.Linear(30, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 12))

    def forward(self, tokens):
        local = self.local(
            torch.cat(
                [self.origin(tokens[..., 0]), self.cell(tokens[..., 1]), tokens[..., 2:].float()],
                dim=-1,
            )
        )
        context = local.mean(1, keepdim=True).expand_as(local)
        logits = self.head(torch.cat([local, context], dim=-1))
        return logits.masked_fill(tokens[..., 4:] == 0, -torch.inf)


class Value(nn.Module):
    """Estimate outcome for the side at the bottom from a hypothetical board."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(25, 12)
        self.mlp = nn.Sequential(
            nn.Linear(60 * 12 + 1, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, inputs):
        x = self.embedding(inputs[:, :60] + 12).flatten(1)
        return self.mlp(torch.cat([x, inputs[:, 60:].float()], 1)).squeeze(-1)
