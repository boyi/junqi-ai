"""Score both alternatives with one shared network, before averaging over armies."""

import torch
from torch import nn

from junqi.models.clearance_value import NAMES
from junqi.models.formation import restore_into
from junqi.search.paired_reply import COUNT, FEATURES

SEEDS = (88001, 88003, 88007, 88019)
VARIANTS = ("static", "one", "both")
WIDTH = 3 + len(FEATURES)


def encode(features, pairs):
    if len(features) != len(NAMES) or len(pairs) != COUNT:
        raise ValueError("incomplete paired observation")
    x = dict(zip(NAMES, features, strict=True))
    result = []
    for pair in pairs:
        arms = []
        for stage, r in enumerate((pair.left, pair.right)):
            if len(r.features) != len(FEATURES):
                raise ValueError("invalid route")
            prior = x["stage_prior" if stage else "old_prior"]
            pressure = x["new_pressure" if stage else "old_pressure"]
            arms.append([stage, prior, pressure, *r.features])
        result.append(arms)
    return result


def tensors(contexts, pairs):
    n = len(contexts)
    x = torch.tensor(contexts, dtype=torch.float32)
    b = torch.tensor(pairs, dtype=torch.float32)
    if (
        not n
        or x.shape != (n, len(NAMES))
        or b.shape != (n, COUNT, 2, WIDTH)
        or not torch.isfinite(x).all()
        or not torch.isfinite(b).all()
        or not (b[..., 0] == torch.tensor([0.0, 1.0])).all()
    ):
        raise ValueError("malformed alternatives")
    return x, b


def mask(b, tag):
    if tag == "both":
        return b
    if tag not in VARIANTS:
        raise ValueError("unknown pairing method")
    y = b.clone()
    visible = (
        (b[..., 0] > 0)
        if tag == "one"
        else torch.zeros_like(b[..., 0], dtype=torch.bool)
    )
    y[..., 3:] *= visible[..., None]
    return y


class PairedValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(NAMES)))
        self.register_buffer("scale", torch.ones(len(NAMES)))
        self.context = nn.Linear(len(NAMES), 12)
        self.route = nn.Linear(WIDTH, 12, bias=False)
        self.score = nn.Sequential(nn.Linear(24, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, x, b):
        context = self.context(((x - self.mean) / self.scale).clamp(-4, 4))
        h = torch.tanh(context[:, None, None, :] + self.route(b))
        # Each comparison uses the other route from the very same draw.
        paired = torch.cat((h, h.flip(2)), dim=-1)
        return self.score(paired).squeeze(-1).sigmoid().mean(1)


def restore(states):
    if not isinstance(states, dict) or states.keys() != set(VARIANTS):
        raise ValueError("missing comparison group")
    models = {}
    for tag, group in states.items():
        if not isinstance(group, list) or len(group) != len(SEEDS):
            raise ValueError("missing paired model")
        nets = [restore_into(PairedValue(), state) for state in group]
        if any((model.scale < 0.1).any() for model in nets):
            raise ValueError("invalid feature scale")
        models[tag] = nets
    return models


@torch.no_grad()
def predict(models, features, pairs):
    x, b = tensors([features], [encode(features, pairs)])
    return {
        tag: tuple(tuple(model(x, mask(b, tag))[0].tolist()) for model in group)
        for tag, group in models.items()
    }


def margins(scores):
    if len(scores) != len(SEEDS):
        raise ValueError("incomplete predictions")
    return tuple(right - left for left, right in scores)
