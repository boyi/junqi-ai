"""Which headquarters is defended? Score only positions with two possible flags."""

from dataclasses import dataclass
from math import exp, log

from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import token_support

SCALE = 100000
HQ = (1, 3)


def mirror(i):
    return i + 4 - 2 * (i % 5)


def side(v, ev, supported, hq):
    """Use original positions even after a screen has moved or been captured."""
    rows = []
    for left in (0, 6, 5, 10, 15):
        i = left if hq == 1 else mirror(left)
        ranks = supported[i]
        rows.extend(
            (
                int(ev.steps[i] == 0 and i in ev.location),
                int(11 in ranks),
                int(ranks == {11}),
                int(v.board[i] < 0),
                int(v.board[i] > 0),
                min(ev.kills[i], 2),
            )
        )
    return [int(any(j == hq for _, j in v.actions)), *rows]


def inputs(search, v):
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    possible = token_support(ev)
    if not all(12 in possible[i] for i in HQ):
        raise ValueError("expected unresolved flag")
    # Conditional reference: normalize the two flag scores of the existing model.
    pred = posterior(search, v, ev, search.distribution(ev, v.history))
    a, b = (max(float(pred[ORIGINS.index(i), 11]), 1e-9) for i in HQ)
    left, right = (side(v, ev, possible, hq) for hq in HQ)
    return [log(a / b), *(x - y for x, y in zip(left, right, strict=True))]


def sigmoid(x):
    p = exp(-abs(x))
    return 1 / (1 + p) if x >= 0 else p / (1 + p)


@dataclass(frozen=True)
class Model:
    weights: tuple[int, ...]

    def left(self, x):
        return sigmoid(sum(w * z for w, z in zip(self.weights, x, strict=True)) / SCALE)
