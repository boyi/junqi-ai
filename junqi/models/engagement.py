"""Rank posterior trained on contact, including the offers players declined."""

import torch
from torch import nn

from junqi.models.contact import quotas
from junqi.models.opportunity import WIDTH, features
from junqi.search.evidence import ORIGINS, RANKS, combat
from junqi.search.guard import entrances
from junqi.search.tracks import trace

# Slots for the 10 possible attackers, eight public position and last-move
# features, the existing sequence prior and the frozen opportunity model.
SIZE = WIDTH + 10 + 8 + 24
CONTACT = slice(WIDTH, WIDTH + 10)


def offers(v, ev):
    targets = {t: [0.0] * 10 for t in ORIGINS}
    for i, j in v.actions:
        if j in ev.at:
            targets[ev.at[j]][v.board[i] - 1] = 1.0
    return targets


@torch.no_grad()
def encode(search, v, ev, prior=None):
    if prior is None:
        prior = search.distribution(ev, v.history)
    observed = features(v, ev)
    declined = search.opportunity(torch.tensor([observed], dtype=torch.float32))[0]
    flag = v.board.index(-12) if -12 in v.board else None
    protected = entrances(flag) if flag is not None else ()
    last = {}
    for k, (tag, i, j, kind, *_) in enumerate(trace(v.history)):
        if kind >= 5:
            last[ORIGINS[tag - 1]] = (k, i, j)
    attackers = offers(v, ev)
    rows = []
    for t, row in zip(ORIGINS, observed, strict=True):
        step, origin, dest = last.get(t, (-2, 0, 0))
        cell = ev.location.get(t)
        rows.append(
            row
            + attackers[t]
            + [
                float(flag is not None),
                float(t in protected),
                float(cell in protected),
                float(t % 5 in (0, 4)),
                float(step == len(v.history) - 1),
                float(step >= 0 and len(v.history) - step <= 5),
                (dest // 5 - origin // 5) / 11,
                abs(origin % 5 - dest % 5) / 4,
            ]
        )
    return torch.cat((torch.tensor(rows, dtype=torch.float32), declined, prior), dim=-1)


class Engagement(nn.Module):
    """Learn which past moves and rank constraints are informative for each token."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(SIZE, 48), nn.SiLU(), nn.Linear(48, 32))
        self.qkv = nn.Linear(32, 64)
        self.head = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 12))

    def forward(self, x):
        h = self.encoder(x)
        q, k, v = self.qkv(h).split((16, 16, 32), -1)
        att = (q.bmm(k.transpose(1, 2)) / 4).softmax(-1)
        logits = self.head(torch.cat((h, att.bmm(v)), -1))
        prior = x[..., -12:]
        z = logits.clamp(-10, 10) + prior.clamp_min(1e-6).log()
        return quotas(z.masked_fill(~x[..., :12].bool(), -torch.inf).softmax(-1), 4)


def outcomes():
    """Map rank probabilities to attacker win (including flag), loss or exchange."""
    table = torch.zeros(12, 10, 3)
    for b in RANKS:
        for a in range(1, 11):
            event = combat(a, b)
            table[b - 1, a - 1, 0 if event == 4 else event - 1] = 1.0
    return table


@torch.no_grad()
def posterior(search, v, ev, prior):
    # In the absence of a potential contact, reproduce the frozen prior.
    if not any(v.board[j] == -13 for _, j in v.actions):
        return prior
    x = encode(search, v, ev, prior)
    return search.engagement(x[None])[0]
