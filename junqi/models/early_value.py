"""Opening return given only one player's pieces and the public record."""

import torch
from torch import nn

from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check

STEPS = (4, 8)
LATER = (16, 32)


def groups(count):
    return [
        count(1),
        sum(count(r) for r in (2, 3, 4)),
        count(5) + count(6),
        count(7),
        count(8),
        count(9),
        count(10),
    ]


def features(v):
    """Symmetric under reflection. Retain the evidence *before* a casualty vanishes."""
    check(v)
    ev = Evidence(v.history)
    b = v.board
    mobile = [r for i, r in enumerate(b) if i not in BASES and 1 <= r <= 10]
    attacks = [(i, j) for i, j in v.actions if b[j] < 0]
    forward = [r for r in b[:30] if r > 0]
    enemy = [ev.options[t] for t in ev.at.values()]
    invaders = [t for i, t in ev.at.items() if i >= 30]
    dead = [q for t, q in ev.options.items() if t not in ev.location]
    traded = [r for _, _, _, c, r, *_ in v.history if c == 3]
    return [
        len(v.history),
        v.history[0][0],
        v.quiet,
        int(-12 in b),
        int(any(e[-2] >= 0 for e in v.history)),
        *groups(mobile.count),
        *groups(forward.count),
        *groups(traded.count),
        len(mobile),
        len(dead),
        len(forward),
        len(invaders),
        sum(i in CAMPS and r > 0 for i, r in enumerate(b)),
        sum(i in CAMPS for i in ev.at),
        sum(r > 0 for r in b[:15]),
        sum(i >= 45 for i in ev.at),
        sum(ev.steps[t] > 0 for t in ev.at.values()),
        sum(ev.kills[t] for t in ev.at.values()),
        sum(ev.kills[t] for t in invaders),
        sum(min(ev.options[t]) >= 7 for t in invaders),
        sum(min(q) >= 7 for q in enemy),
        sum(9 in q and min(q) >= 7 for q in enemy),
        sum(10 not in q for q in enemy),
        sum(len(q) == 1 for q in enemy),
        sum(max(q) <= 6 for q in dead),
        sum(min(q) >= 7 for q in dead),
        sum(q == {10} for q in dead),
        sum(9 in q for q in dead),
        len(v.actions),
        len({i for i, _ in v.actions}),
        len(attacks),
        len({j for _, j in attacks}),
        sum(j < 15 for _, j in v.actions),
        sum(b[i] >= 7 for i, _ in attacks),
        sum(b[i] == 10 and v.moved[j] for i, j in attacks),
        sum(ev.kills[ev.at[j]] > 0 for _, j in attacks),
        sum(c == 1 and not s for s, _, _, c, *_ in v.history),
        sum(c == 1 and s for s, _, _, c, *_ in v.history),
    ]


class EarlyValue(nn.Module):
    """A small return head, trained only on searched self-play openings."""

    def __init__(self, width, steps=STEPS):
        super().__init__()
        if steps not in (STEPS, LATER):
            raise ValueError("unknown opening horizons")
        self.steps = steps
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, x):
        x = ((x - self.mean) / self.scale).clamp(-5, 5)
        return self.net(x).flatten()


def predict(models, views):
    if not views:
        return []
    x = torch.tensor([features(v) for v in views], dtype=torch.float32)
    return torch.stack([m(x).sigmoid() for m in models]).mean(0).tolist()
