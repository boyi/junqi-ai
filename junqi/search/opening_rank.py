"""Use the opponent's first public action to calibrate the mover's rank."""

from collections import Counter, defaultdict
from math import fsum

from junqi.search import riposte
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.reflection import action
from junqi.search.sampling import supported

STRENGTH = 8


def signature(move):
    return min(move, action(move))


def fit(played):
    """One vote per distinct archived opponent half, never per score or reply."""
    table = defaultdict(Counter)
    for half, m in played.items():
        i, _ = m
        if len(half) != 30 or not 0 <= i < 30 or not 1 <= -half[i] <= 10:
            raise ValueError("not an opponent's opening move")
        table[signature(m)][-half[i]] += 1
    return dict(table)


def observed(v):
    check(v)
    if len(v.history) != 1 or not v.history[0][0]:
        return None
    _, i, j, c, *_ = v.history[0]
    if c not in (0, 1) or v.board[j] != -13:
        return None
    return i, j


def predict(search, v, table):
    """Condition action counts on compatible identities, with a neural prior."""
    m = observed(v)
    if m is None:
        return None
    j = m[1]
    ev = Evidence(v.history, stable_sampling=True)
    support = supported(ev)
    prior = riposte.belief(search, v, ev, support)[j]
    counts = table.get(signature(m), {})
    n = sum(counts.get(r, 0) for r in prior)
    post = {
        r: (counts.get(r, 0) + STRENGTH * p) / (n + STRENGTH) for r, p in prior.items()
    }
    return prior, post


def weights(boards, origin, posterior):
    """Only price simulated armies. For missing strata use the pooled mean."""
    ranks = [-b[origin] for b in boards]
    counts = Counter(ranks)
    if not ranks or set(ranks) - posterior.keys():
        raise ValueError("incompatible sampled identity")
    if (
        not all(0 <= x <= 1 for x in posterior.values())
        or abs(fsum(posterior.values()) - 1) > 1e-6
    ):
        raise ValueError("invalid posterior")
    missing = fsum(p for r, p in posterior.items() if r not in counts)
    return [posterior[r] / counts[r] + missing / len(ranks) for r in ranks]
