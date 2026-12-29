"""Spend the fixed reply budget on the highest probability individual actions."""

import torch
from torch import nn

from junqi.models import recapture, tempo
from junqi.models.formation import restore_into


class Conditional(nn.Module):
    """Compare a move to the prior-weighted alternatives in the same group."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(tempo.WIDTH + 2, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, scores, mask):
        # Each row is one nonempty group. No unselected move enters its pool.
        raw = scores.masked_fill(~mask, -torch.inf)
        p = raw.softmax(1)
        gap = (raw - raw.amax(1, keepdim=True)).clamp_min(-16) / 16
        features = torch.cat((x, torch.stack((gap, p), -1)), -1)
        z = self.encoder(features.masked_fill(~mask.unsqueeze(-1), 0))
        context = (p.unsqueeze(-1) * z).sum(1, keepdim=True)
        correction = self.head(torch.cat((z, z - context), -1))
        return raw + correction.squeeze(-1)


def restore(params):
    if not isinstance(params, dict) or "mode" not in params:
        raise ValueError("invalid breadth checkpoint")
    if set(params) == {"mode"} and params["mode"] == "prior":
        return "prior", None
    if set(params) == {"mode", "state"} and params["mode"] in (
        "learned",
        "guarded",
        "stable",
    ):
        with torch.random.fork_rng(devices=[]):
            return params["mode"], restore_into(Conditional(), params["state"])
    raise ValueError("invalid breadth checkpoint")


def contact_mask(views, legal):
    """Group only legal attacks on the last surviving mover."""
    labels = torch.zeros_like(legal)
    for i, v in enumerate(views):
        labels[i, recapture.groups(v)[1]] = True
    return labels


def conditional_scores(x, logits, legal, contact, model):
    if model is None:
        return logits.masked_fill(~legal, -torch.inf)
    scores = torch.full_like(logits, -torch.inf)
    for mask in (legal & ~contact, legal & contact):
        live = mask.any(1)
        if live.any():
            group = model(x[live], logits[live], mask[live])
            scores[live] = torch.where(mask[live], group, scores[live])
    return scores


def probabilities(scores, groups, rate):
    """Factor the full distribution before truncation. Never softmax an empty group."""
    result = torch.zeros_like(scores)
    for k, idx in enumerate(groups):
        if idx:
            mass = (rate if k else 1.0 - rate) if groups[1 - k] else 1.0
            result[idx] = scores[idx].softmax(0) * mass
    return result


def shortlist(p, count):
    """Keep the 067 simulation count. Resolve ties in legal action order."""
    indices = p.argsort(descending=True, stable=True)[:count]
    weights = p[indices]
    return indices.tolist(), weights / weights.sum()


@torch.no_grad()
def predictions(actor, views):
    """Return action probabilities and budget using only each defender's view."""
    student = actor.search.entry_replies
    _, net = actor.search.recapture
    _, model = actor.search.breadth
    features = student.features(actor, views)
    x, legal, _ = features
    base = student(*features)
    raw = conditional_scores(x, base, legal, contact_mask(views, legal), model)
    for v, logits, scores in zip(views, base, raw, strict=True):
        old, desc, guaranteed = recapture.options(v, logits)
        rate = None
        if desc is not None:
            rate = net(torch.tensor(desc, dtype=torch.float32)).sigmoid().item()
        p = probabilities(scores[: len(v.actions)], recapture.groups(v), rate)
        yield old, rate, p, scores[: len(v.actions)], guaranteed


def forecasts(actor, views):
    for old, rate, p, _, _ in predictions(actor, views):
        yield old, rate, p


def guarded(groups, old, rate, p, scores, guaranteed):
    """Keep a certain reply and a competing plan, preserving the calibrated group mass."""
    other, take = groups
    if guaranteed:
        # old[1] is the representative for which removal was actually checked.
        idx = [other[scores[other].argmax().item()], old[1]]
        return idx, {"average": rate, "challenge": 1.0}
    idx, weights = shortlist(p, len(old))
    if len(idx) == 1:
        return idx, {}
    first, second = (i in take for i in idx)
    weight = weights[1].item()
    if first != second:
        weight = rate if second else 1.0 - rate
    return idx, {"average": weight, "challenge": weight}


def plans(actor, views):
    result = {}
    mode, _ = actor.search.breadth
    for v, (old, rate, p, scores, certain) in zip(
        views, predictions(actor, views), strict=True
    ):
        if mode in ("guarded", "stable"):
            idx, rates = guarded(recapture.groups(v), old, rate, p, scores, certain)
        else:
            idx, weights = shortlist(p, len(old))
            rates = {"average": weights[1].item()} if len(idx) == 2 else {}
        result[v] = ([v.actions[i] for i in idx], rates)
    return result


def leave_pairs_out(value, x):
    """Drop matched draws, retaining both candidates and equal source weights."""
    from junqi.models.contrast import SAMPLES, WIDTH

    if x.shape != (2 * SAMPLES, WIDTH) or not (
        x[:SAMPLES, 8].eq(1).all() and x[SAMPLES:, 8].eq(0).all()
    ):
        raise ValueError("expected ordered pairs of contrast draws")
    keep = ~torch.eye(SAMPLES, dtype=torch.bool, device=x.device)
    samples = x[keep.repeat(1, 2).nonzero()[:, 1]].reshape(
        SAMPLES, 2 * (SAMPLES - 1), WIDTH
    )
    return value(samples)[0]
