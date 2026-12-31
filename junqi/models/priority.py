"""Estimate the difference in local exchange value between two legal attackers."""

import torch
from torch import nn

from junqi.models.ambush import WIDTH


class Priority(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(WIDTH))
        self.register_buffer("sd", torch.ones(WIDTH))
        self.body = nn.Sequential(nn.Linear(WIDTH, 40), nn.SiLU(), nn.Linear(40, 24))
        self.score = nn.Sequential(nn.Linear(72, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, a, b):
        x = self.body((a - self.mu) / self.sd)
        y = self.body((b - self.mu) / self.sd)

        def compare(u, v):
            return self.score(torch.cat([u, v, v - u], 1))

        # Exchanging the two branches flips the signed value, exchanges
        # better/worse logits and preserves the tie logit.
        p = compare(x, y)
        q = compare(y, x)
        return (p[:, :3] + q[:, [2, 1, 0]]) * 0.5, (p[:, 3] - q[:, 3]) * 0.5


def load(path):
    out = []
    with torch.random.fork_rng(devices=[]):
        for state in torch.load(path, map_location="cpu", weights_only=True):
            m = Priority()
            m.load_state_dict(state)
            out.append(m.eval())
    if not out:
        raise ValueError("empty ensemble")
    return out


@torch.no_grad()
def infer(nets, a, b):
    z = [net(a, b) for net in nets]
    return torch.stack([x.softmax(1) for x, y in z]).mean(0), torch.stack(
        [y for x, y in z]
    ).mean(0)
