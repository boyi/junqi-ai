"""A shared utility for attacks, anchored at the quiet alternative."""

import torch
from torch import nn

from junqi.models.swing import WIDTH

SIZE = 4 * WIDTH


def inputs(x, mass):
    """Use expected signals and their individual combat contributions.

    x is expanded from the pre-move view. Actual results, armies and
    continuations have no place in this function.
    """
    if x.ndim != 3 or x.shape[1:] != (3, WIDTH) or mass.shape != (len(x), 2, 3):
        raise ValueError("unexpected contact features")
    contributions = mass.unsqueeze(-1) * x.unsqueeze(1)
    return torch.cat((contributions.sum(-2), contributions.flatten(-2)), dim=-1)


class Preference(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(SIZE, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(SIZE, dtype=torch.float64))
        self.register_buffer("coefficients", torch.zeros(SIZE + 1, dtype=torch.float64))

    def transform(self, data):
        normalized = ((data.double() - self.mean) / self.scale).clamp(-5, 5)
        return torch.cat((normalized, torch.ones_like(normalized[..., :1])), dim=-1)

    def estimate(self, x, mass):
        logits = self.transform(inputs(x, mass)) @ self.coefficients
        return torch.tanh(logits / 2)


def restore(params):
    model = Preference()
    if not isinstance(params, dict) or params.keys() != model.state_dict().keys():
        raise ValueError("invalid preference parameters")
    for key, spec in model.state_dict().items():
        t = params[key]
        if (
            not isinstance(t, torch.Tensor)
            or t.shape != spec.shape
            or t.dtype != spec.dtype
            or not torch.isfinite(t).all()
            or t.abs().max() > 1000
        ):
            raise ValueError("invalid preference parameters")
    if params["scale"].min() < 0.01:
        raise ValueError("invalid preference scale")
    model.load_state_dict(params)
    return model.eval()
