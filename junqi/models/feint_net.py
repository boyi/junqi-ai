"""Estimate how our officer looks to the opponent before predicting contact."""

import torch
from torch import nn

from junqi.models.feint import WIDTH

SEEDS = (1031, 1033, 1037)
MODES = ("joint", "plain")


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.read = nn.Sequential(
            nn.Linear(36, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 3)
        )
        self.reply = nn.Sequential(
            nn.Linear(WIDTH + 3, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        z = ((x - self.mean) / self.scale).clamp(-6, 6)
        # Drop the mover's explicit rank, comparisons to that rank and the
        # contact chosen by rank-dependent sorting. Keep location and history.
        signal = torch.cat((z[:, 2:24], z[:, 26:28], z[:, 29:41]), 1)
        belief = self.read(signal)
        reply = self.reply(torch.cat((z, belief.softmax(1)), 1))
        return belief, reply


@torch.no_grad()
def predict(nets, x):
    if not nets or x.ndim != 2 or x.shape[1] != WIDTH or not torch.isfinite(x).all():
        raise ValueError("invalid response input")
    result = []
    for net in nets:
        seen, answer = net(x)
        p = answer.softmax(1)
        # Bomb, senior, contact, uncompensated loss.
        result.append(
            torch.cat(
                (seen.softmax(1)[:, :2], p[:, 1:].sum(1, keepdim=True), p[:, 2:]), 1
            )
        )
    return torch.stack(result)


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("version") != "103" or set(data["models"]) != set(MODES):
        raise ValueError("wrong response checkpoint")
    out = {}
    with torch.random.fork_rng(devices=[]):
        for mode in MODES:
            states = data["models"][mode]
            if len(states) != len(SEEDS):
                raise ValueError("incomplete ensemble")
            out[mode] = []
            for state in states:
                net = Response()
                net.load_state_dict(state)
                if (net.scale < 0.05).any() or not all(
                    torch.isfinite(w).all() for w in net.state_dict().values()
                ):
                    raise ValueError("invalid response weights")
                out[mode].append(net.requires_grad_(False).eval())
    return out
