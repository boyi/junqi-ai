"""Learn correlated flag assaults under exactly two bombs and three mines.

Every original token, live or dead, contributes one factor. Other ranks
remain conditionally independent within a mixture component. Tactical
callers must still check complete army feasibility separately.
"""

import torch
from torch import nn
from torch.nn.functional import pad

from junqi.models.opportunity import WIDTH


def partition(weights):
    """Coefficient of b**2 m**3 in prod_i(other_i + bomb_i*b + mine_i*m)."""
    others = weights[..., :9].sum(-1) + weights[..., 11]
    bombs, mines = weights[..., 9], weights[..., 10]
    z = weights.new_zeros((*others.shape[:-1], 3, 4))
    z[..., 0, 0] = 1
    for a, b, m in zip(*(v.unbind(-1) for v in (others, bombs, mines)), strict=True):
        z = (
            z * a[..., None, None]
            + pad(z[..., :-1, :], (0, 0, 1, 0)) * b[..., None, None]
            + pad(z[..., :-1], (1, 0)) * m[..., None, None]
        )
    return z[..., 2, 3]


def probability(gate, weights, queries, normal=None):
    """Condition each mode first. Modes are probabilities given the history."""
    if normal is None:
        normal = partition(weights)
    if not torch.all(normal > 0):
        raise ValueError("empty or underflowed bomb/mine distribution")
    joint = partition(weights * queries[:, None])
    return ((joint / normal) * gate).sum(-1).clamp(0, 1)


def marginals(gate, weights):
    """Diagnostic independent control using the identical conditional marginals."""
    with torch.inference_mode(False), torch.enable_grad():
        w = weights.detach().clone().requires_grad_()
        z = partition(w)
        derivative = torch.autograd.grad(z.log().sum(), w)[0]
    return (gate[..., None, None] * weights * derivative).sum(1)


class Arsenal(nn.Module):
    """Infer three latent styles. No style or side label is supplied."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(WIDTH + 4 + 12, 32), nn.SiLU())
        self.gate = nn.Linear(32, 3)
        self.delta = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 36))

    def forward(self, x, prior):
        h = self.local(torch.cat((x, prior), -1))
        mean = h.mean(1)
        gate = self.gate(mean).softmax(-1)
        raw = self.delta(torch.cat((h, mean[:, None].expand_as(h)), -1))
        change = raw.reshape(len(x), x.size(1), 3, 12).transpose(1, 2)
        logits = prior.clamp_min(1e-9).log()[:, None] + 4 * (change / 4).tanh()
        allowed = x[:, None, :, :12].bool()
        return gate.double(), logits.masked_fill(~allowed, -torch.inf).softmax(
            -1
        ).double()
