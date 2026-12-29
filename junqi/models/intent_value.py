"""A latent next decision and a separate terminal advantage for each continuation."""

import torch
from torch import nn

from junqi.models.clearance_value import NAMES as BASE
from junqi.models.formation import restore_into
from junqi.search.intent import NAMES as EXTRA

WIDTH = len(BASE) + len(EXTRA)
SEEDS = (85001, 85003, 85007, 85009)


class Continuation(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.hidden = nn.Sequential(nn.Linear(WIDTH, 16), nn.Tanh())
        self.outcome = nn.Linear(16, 3)
        self.value = nn.Linear(16, 3)

    def forward(self, x):
        h = self.hidden(((x - self.mean) / self.scale).clamp(-4, 4))
        logits = self.outcome(h)
        points = self.value(h).tanh()
        return logits, points, (logits.softmax(-1) * points).sum(-1)


def restore(states):
    if not isinstance(states, list) or len(states) != len(SEEDS):
        raise ValueError("invalid continuation ensemble")
    result = []
    for weights in states:
        model = restore_into(Continuation(), weights)
        if (model.scale < 0.1).any():
            raise ValueError("invalid feature scale")
        result.append(model)
    return result


@torch.no_grad()
def estimate(models, x):
    # Mix within each member, then average. Never pass a realized reply to the model.
    results = [model(x) for model in models]
    probs = torch.stack([logit.softmax(-1) for logit, _, _ in results]).mean(0)
    value = torch.stack([gain for _, _, gain in results]).mean(0)
    return probs, value
