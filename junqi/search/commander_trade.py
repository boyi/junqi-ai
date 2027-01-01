"""If our commander wins, which kind of recapture would reveal both flags?"""

from math import fsum

from junqi.envs.game import CAMPS
from junqi.models.riposte import probability
from junqi.search import regroup, riposte
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def replies(v, m):
    """Support conditional on winning, *before* seeing the result or the reply."""
    check(v)
    i, j = m
    if m not in v.actions or v.board[i] != 9 or not riposte.valid(v.board, m):
        raise ValueError("expected a commander attack")
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    if min(g.known[j]) >= 9:
        return {}
    # Constraining the victim can rule out a previously possible reply.
    future = Evidence((*v.history, (0, i, j, 1, 9, -1, -1)))
    left = supported(future)
    return {
        x: left[x] & ranks
        for x, y, ranks in riposte.challenges(g, m)
        if y == j and left[x] & ranks
    }


def features(search, v, m):
    """Keep distinct mass for commanders and bombs at legal replying stations."""
    options = replies(v, m)
    if not options:
        return None
    ev = Evidence(v.history, stable_sampling=True)
    rows = riposte.belief(search, v, ev, supported(ev))
    last = v.history[-1][2] if v.history and v.history[-1][3] in (0, 1) else None
    blocks = []
    for rank in (9, 10):
        p = {
            i: max(1e-9, rows[i][rank]) for i, ranks in options.items() if rank in ranks
        }
        blocks.append(
            [
                len(p),
                fsum(p.values()),
                max(p.values(), default=0.0),
                p.get(last, 0.0),
                fsum(w for i, w in p.items() if v.moved[i]),
                fsum(w for i, w in p.items() if i in CAMPS),
            ]
        )
    a, b = blocks
    return [a[1] / (a[1] + b[1]), *a, *b, min(80, len(v.history)), m[1] // 5]


def estimate(model, x):
    if x is None:
        return None
    if x[0] in (0, 1):
        return x[0]
    return probability(model, x)


class Player(regroup.Player):
    """Only veto the first delay. The original 140 policy then plays the rest."""

    def __init__(self, base, risk, model):
        super().__init__(base, risk, "develop", True)
        self.exchange = model

    def first(self, v, q):
        if v.board[q.attack[0]] == 9:
            p = estimate(self.exchange, features(self.base.actor.search, v, q.attack))
            if p is not None and p >= 0.5:
                return None
        return super().first(v, q)
