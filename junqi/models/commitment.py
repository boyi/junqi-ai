"""Predict the result of committing to an entry instead of the waiting move."""

from math import log1p

import torch
from torch import nn

from junqi.agents.inference import neural_prior
from junqi.envs.game import CAMPS
from junqi.models.arsenal import probability
from junqi.models.engagement import outcomes, posterior
from junqi.models.pursuit import conditions, encode, estimate, mask, possible, routes
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import entrances
from junqi.search.pursuit import screen

TABLE = outcomes()
SIZE = 83


def alternative(v, attack, prior):
    """Rank non-entry moves and check safety in chunks, without referee data."""
    raids = set(routes(v))
    if attack not in raids:
        return None
    weights = dict(zip(v.actions, prior, strict=True))
    moves = sorted(
        (m for m in v.actions if m not in raids),
        key=lambda m: (-weights[m], m),
    )
    for start in range(0, len(moves), 4):
        batch = moves[start : start + 4]
        safe = screen(v, attack, batch)
        if safe:
            return next(m for m in batch if m in safe)
    return None


@torch.no_grad()
def features(actor, v, attack, wait, prior=None):
    s = actor.search
    ev = Evidence(v.history, stable_sampling=True)
    query = conditions(v, ev, attack)
    tests = torch.tensor([mask(query)])
    old = torch.tensor([encode(ev, v)], dtype=torch.float32)
    z = s.pursuit(old)
    raw = s.distribution(ev, v.history)
    belief = posterior(s, v, ev, raw)
    feasible = possible(ev, query)
    f = [
        probability(*s.arsenal(old, z), tests).item() if feasible else 0.0,
        estimate(belief, tests).item() if feasible else 0.0,
        estimate(z, tests).item() if feasible else 0.0,
    ]
    flag = v.board.index(-12)
    entry = entrances(flag)
    i, j = attack
    a, b = wait
    priors = neural_prior(actor, v) if prior is None else prior
    for start, end in (attack, wait):
        rank = v.board[start]
        target = ev.at.get(end)
        hit = [1, 0, 0]
        if target is not None:
            hit = (belief[ORIGINS.index(target)] @ TABLE[:, rank - 1]).tolist()
        f.extend(
            [
                *hit,
                float(target is not None),
                float(end in CAMPS),
                float(end in (0, 4)),
                start // 5 / 11,
                end // 5 / 11,
                abs(start % 5 - flag) / 4,
                abs(end % 5 - flag) / 4,
                rank / 10,
                float(rank == 1),
                float(rank >= 7),
                priors[v.actions.index((start, end))],
            ]
        )
    f.extend(
        [
            float(i == a),
            float(j == flag + 5),
            float(v.board[j] == 0),
            sum(v.board[c] < 0 for c in entry) / 3,
            sum(v.board[c] == 0 for c in entry) / 3,
            log1p(len(v.history)) / 5,
            v.quiet / 70,
            len(v.actions) / 60,
            len(routes(v)) / 10,
            len(ev.at) / 25,
            sum(r > 0 for r in v.board) / 25,
            sum(1 <= r <= 10 for r in v.board) / 25,
            sum(0 < r <= 10 and k < 15 for k, r in enumerate(v.board)) / 5,
            float(v.board.count(9) == 0),
            float(a in entry),
            float(b < 10),
        ]
    )
    f.extend(v.board.count(r) / 3 for r in range(1, 11))
    live = [ORIGINS.index(t) for t in ev.at.values()]
    f.extend((belief[live, :10].sum(0) / 3).tolist())
    # Identity of the immediate target and the mass of plausible refutations
    # from other pieces. The rank mask includes engineer-only rail replies.
    bad = belief * (1 - tests[0])
    if j in ev.at:
        bad[ORIGINS.index(ev.at[j])] = 0
    f.extend(bad.sum(0).tolist())
    f.extend(
        [
            bad.sum(1).max().item(),
            float(feasible),
            log1p(len(query)),
            float(v.board.count(1) == 1),
        ]
    )
    if len(f) != SIZE:
        raise ValueError(f"wrong feature count {len(f)}")
    return f


class Commitment(nn.Module):
    """Marginalize four possible raid outcomes over a paired terminal result."""

    def __init__(self, *, direct=False):
        super().__init__()
        self.direct = direct
        self.body = nn.Sequential(
            nn.Linear(SIZE, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU()
        )
        self.event = None if direct else nn.Linear(24, 4)
        self.delta = nn.Linear(24, 5 if direct else 4 * 5)

    def forward(self, x):
        h = self.body(x)
        if self.direct:
            return None, self.delta(h)
        return self.event(h), self.delta(h).unflatten(-1, (4, 5))


def forecast(events, delta):
    """Output probabilities for waiting minus attacking, from -1 through +1."""
    if events is None:
        return delta.softmax(-1)
    return (events.softmax(-1).unsqueeze(-1) * delta.softmax(-1)).sum(-2)
