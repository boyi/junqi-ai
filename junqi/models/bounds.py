"""Estimate the benefit of waiting without an independent combat bonus."""

import torch
from torch import nn

from junqi.models.formation import restore_into


def reverse(x):
    """Exchange the moves within each sample, keeping its source unchanged."""
    leaves = x[..., 9:].unflatten(-1, (3, 2)).flip(-1).flatten(-2)
    return torch.cat([x[..., 4:8], x[..., :4], x[..., 8:9], leaves], -1)


def evidence(parent, x):
    """Require the same sign in both orderings of the two moves.

    The frozen model weights worlds differently depending on the order of
    combat outcomes. Keep the smaller benefit supported in both orders.
    """
    first, _ = parent.components(x)
    opposite, _ = parent.components(reverse(x))
    lower = torch.minimum(first, -opposite)
    upper = torch.maximum(first, -opposite)
    delta = lower.clamp_min(0) + upper.clamp_max(0)

    # The mixture weights see how different the two moves are but cannot
    # identify which was the proposed replacement. All summaries are per game.
    gain = x[..., 10::2] - x[..., 9::2]
    source = 2 * x[..., 8:9] - 1
    a, b = x[..., :4], x[..., 4:8]
    context = torch.cat(
        [
            delta.abs(),
            gain.abs().mean(1),
            gain.square().mean(1),
            (source * gain).mean(1).abs(),
            (0.5 * (a + b)).mean(1),
            (a - b).mean(1).abs(),
            (a * b).mean(1),
        ],
        -1,
    )
    return delta, context


class Mixture(nn.Module):
    """Convex combination of three estimates and abstention (zero)."""

    def __init__(self):
        super().__init__()
        self.logits = nn.Linear(24, 4)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, delta, context):
        weights = self.logits(context).softmax(-1)
        return (weights[:, :3] * delta).sum(-1)


class BoundedValue(nn.Module):
    def __init__(self, parent, mode, mixture=None):
        super().__init__()
        self.parent = parent
        self.mode = mode
        self.mixture = mixture

    def forward(self, x):
        delta, reply = self.parent.components(x)
        if self.mode == "mixture":
            gain = self.mixture(*evidence(self.parent, x))
        else:
            gain = (delta * self.parent.horizon.softmax(-1)).sum(-1)
            if self.mode == "limit":
                raw = gain + self.parent.correction(reply).squeeze(-1)
                gain = raw.clamp(
                    min=delta.amin(-1).clamp_max(0),
                    max=delta.amax(-1).clamp_min(0),
                )
        return gain.clamp(-1, 1), reply.reshape(-1, 2, 4)


def restore(parent, params):
    if not isinstance(params, dict) or "mode" not in params:
        raise ValueError("invalid bounded value")
    mode = params["mode"]
    mode = mode if isinstance(mode, str) else None
    if mode in ("plain", "limit") and set(params) == {"mode"}:
        mixture = None
    elif mode == "mixture" and set(params) == {"mode", "state"}:
        with torch.random.fork_rng(devices=[]):
            mixture = restore_into(Mixture(), params["state"])
    else:
        raise ValueError("invalid bounded value configuration")
    return BoundedValue(parent, mode, mixture).eval().requires_grad_(False)
