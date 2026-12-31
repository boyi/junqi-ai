"""Learn a paired score difference at the first eligible railway alarm."""

from dataclasses import dataclass
from math import log

import numpy as np

from junqi.agents.inference import neural_prior
from junqi.search import rail_alarm as rail
from junqi.search import rail_intent as intent
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check


def local(actor, c):
    v = c.root
    check(v)
    d = rail.Defence(v)
    ev = Evidence(v.history)
    pred = actor.search.distribution(ev, v.history).tolist()

    def chance(s):
        row = pred[ORIGINS.index(ev.at[s.source])]
        support = sorted(d.guard.known[s.source])
        return row[0] / sum(row[r - 1] for r in support)

    k = max(c.signals, key=chance)
    p = chance(k)
    prior = neural_prior(actor, v)

    def value(m):
        return log(max(prior[v.actions.index(m)], 1e-8))

    return [
        p,
        log(max(p, 1e-8)),
        value(c.move) - value(c.old),
        int(k.kind == "arrival"),
        int(k.kind == "front"),
        int(v.board[v.board.index(12) - 5] == 11),
        int(c.holds_three),
        int(v.board[c.old[1]] < 0),
        int(v.board[c.move[1]] < 0),
        v.board[c.old[0]],
        v.board[c.move[0]],
        sum(x > 0 for x in v.board),
        sum(x < 0 for x in v.board),
        v.quiet,
        len(v.actions),
    ]


def evidence(readings):
    d = max(readings, key=lambda q: q.prior)
    return [x / intent.COUNT for a, b in (d.search, d.policy) for x in (a - b, a + b)]


@dataclass(frozen=True)
class Value:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    behavior: bool

    def delta(self, vector):
        x = np.asarray(vector, dtype=np.float64)
        if x.shape != (len(self.coef),) or not np.isfinite(x).all():
            raise ValueError("invalid feature vector")
        return float(self.intercept + (x - self.mean) / self.scale @ self.coef)


def fit(x, y, behavior):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(np.abs(y) > 1)
    ):
        raise ValueError("invalid paired outcomes")
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    coef = np.linalg.solve(
        z.T @ z + len(y) / 2 * np.eye(x.shape[1]), z.T @ (y - y.mean())
    )
    return Value(tuple(mean), tuple(scale), tuple(coef), float(y.mean()), behavior)


class Once:
    """Used by one controller for one game. A rejected offer spends the option."""

    MODES = ("wide",)

    def __init__(self, model):
        self.model = model
        self.used = False

    def propose(self, actor, v, old):
        if self.used:
            return None
        strategy = intent if self.model.behavior else rail
        c = strategy.propose(actor, v, old)
        if c is None:
            return None
        self.used = True
        x = local(actor, c)
        if self.model.behavior:
            x += evidence(c.readings)
        return c if self.model.delta(x) > 0 else None
