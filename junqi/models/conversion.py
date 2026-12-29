"""Estimate win, draw and loss after a contact, from one player's observation."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import combat


def features(v, action, outcome, ev, known):
    """Before choosing, condition on each *possible* combat result separately.

    Do not use even a new flag reveal. Only the pre-move information and one
    of the three outcomes are available to this conditional predictor.
    """
    i, j = action
    if v.board[i] <= 0 or v.board[j] >= 0 or outcome not in (1, 2, 3):
        raise ValueError("expected contact, excluding a flag capture")
    ranks = {r for r in known[j] if combat(v.board[i], r) == outcome}
    if not ranks:
        raise ValueError("impossible combat outcome")
    b = list(v.board)
    if outcome != 2:
        b[j] = b[i] if outcome == 1 else 0
    b[i] = 0
    own = [x for x, r in enumerate(b) if x not in BASES and 1 <= r <= 10]
    away = [x for x, r in enumerate(b) if x not in BASES and r < 0]
    options = {x: (ranks if x == j else known[x]) for x in away}
    certain = {x for x in away if max(options[x]) < 11}
    possible = {x for x in away if min(options[x]) <= 10}
    touched = [x for x in away if ev.steps[ev.at[x]]]
    enemy = list(b)
    for x in away:
        enemy[x] = -min(options[x])
    ours, theirs = moves(b, 0), moves(enemy, 1)
    active = {x for x, _ in ours}
    targets = {y for _, y in theirs if b[y] > 0}
    home = b.index(12)
    gates = (home - 1, home + 1, home - 5)
    flags = [x for x in (1, 3) if b[x] < 0 and 12 in known[x]]
    if outcome == 2 and j in flags:
        flags.remove(j)
    signals = [
        len(own),
        len(active),
        len(away),
        len(certain),
        len(possible),
        len(own) - len(possible),
        len(own) - len(certain),
        len(ours),
        len(theirs),
        len({x for x, _ in theirs}),
        sum(b[y] < 0 for _, y in ours),
        len(active - targets),
        len(touched),
        sum(ev.kills[ev.at[x]] for x in away),
        sum(x < 30 for x in own),
        sum(x >= 30 for x in possible),
        sum(x in CAMPS for x in own),
        sum(x in CAMPS for x in possible),
        max((b[x] for x in own if b[x] != 10), default=0),
        max((b[x] for x in active - targets if b[x] != 10), default=0),
        len(flags) == 1,
        home in targets,
        sum(b[x] == 11 for x in gates),
        sum(b[x] < 0 for x in gates),
        sum(b[x] == 0 for x in gates),
        sum(y in gates for _, y in theirs),
        sum(y in flags for _, y in ours),
        sum(y in BASES for _, y in theirs),
        sum(y in BASES for _, y in ours),
        sum(x < 10 for x in active),
        sum(x >= 50 for x in possible),
        j in targets,
        j < 10,
        j >= 50,
        v.moved[j],
        min(ranks),
        max(ranks),
        11 in ranks,
        9 in ranks,
        10 in ranks,
        outcome == 1,
        outcome == 2,
        outcome == 3,
    ]
    for rank in range(1, 11):
        signals.extend((sum(b[x] == rank for x in own), v.board[i] == rank))
    return list(map(float, signals))


WIDTH = 63


class Conversion(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 32), nn.SiLU(), nn.Dropout(0.15), nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.net(((x - self.mean) / self.scale).clamp(-6, 6))


def restore(state):
    model = Conversion()
    if not isinstance(state, dict) or state.keys() != model.state_dict().keys():
        raise ValueError("invalid conversion critic")
    for key, spec in model.state_dict().items():
        x = state[key]
        if (
            not isinstance(x, torch.Tensor)
            or x.shape != spec.shape
            or x.dtype != spec.dtype
            or not torch.isfinite(x).all()
            or x.abs().max() > 1000
        ):
            raise ValueError("invalid conversion parameters")
    if state["scale"].min() < 0.01:
        raise ValueError("invalid conversion scale")
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)
