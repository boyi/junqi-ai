"""Score trading and losing separately before deciding to retreat."""

from dataclasses import dataclass
from functools import partial

import torch

from junqi.models import quiet_outcome as value
from junqi.models.engagement import posterior
from junqi.search import active
from junqi.search import decline_trade as trade
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.sampling import supported


def outcomes(v, q):
    active.p.check(v)
    i, j = q.old
    if q.old not in v.actions or not 1 <= v.board[i] < 9:
        raise ValueError("expected legal attack without commander reveal")
    # Neither army loses its commander in these two branches. The public
    # combat result and our own lost rank suffice to encode both afterstates.
    e = Evidence(v.history, stable_sampling=True)
    ranks = supported(e)[j]
    if not trade.uncertain(v.board[i], ranks) or tuple(sorted(ranks)) != q.ranks:
        raise ValueError("incorrect outcome support")
    rows = []
    for result in (2, 3):
        b = list(v.board)
        b[i] = 0
        if result == 3:
            b[j] = 0
        h = v.history + ((0, i, j, result, v.board[i], -1, -1),)
        rows.append(value.vector(b, h, 0))
    return e, [*rows, value.direct(v, q.move)]


@dataclass(frozen=True)
class Forecast:
    probability: float
    lost: float
    traded: float
    retreat: float

    def gain(self):
        p = self.probability
        return self.retreat - ((1 - p) * self.lost + p * self.traded)


@torch.no_grad()
def forecast(actor, models, v, q):
    e, rows = outcomes(v, q)
    search = actor.search
    p = posterior(search, v, e, search.distribution(e, v.history))
    i, j = q.old
    row = p[ORIGINS.index(e.at[j])].tolist()
    mass = sum(row[r - 1] for r in q.ranks)
    if mass <= 0:
        raise ValueError("empty rank posterior")
    chance = sum(row[r - 1] for r in q.ranks if combat(v.board[i], r) == 3) / mass
    return Forecast(
        chance, *(w + d / 2 for _, d, w in value.predict(models, rows).tolist())
    )


@dataclass
class Gate:
    actor: object
    models: list

    def __call__(self, v, q):
        if not trade.protected(v, q) or v.board[q.old[0]] == 9:
            return False
        return forecast(self.actor, self.models, v, q).gain() > value.MARGIN


def candidate(actor, v, old, *, retry):
    q = trade.propose(actor, v, old, reach=True)
    if retry and q and not trade.protected(v, q):
        # Both orders use exactly the same admissible set. The alternative
        # must still pass the teammate veto AND the expected-value check.
        other = trade.propose(actor, v, old)
        if other is None:
            raise ValueError("inconsistent retreat set")
        return other
    return q


def player(base, models, *, retry=False):
    return active.Player(
        base,
        proposal=partial(candidate, retry=retry),
        accept=Gate(base.actor, models),
    )
