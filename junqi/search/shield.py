"""Stratify the four root armies by the same uncertain rear threat."""

from bisect import bisect_right
from itertools import accumulate

import torch

from junqi.models.shield import distribution
from junqi.search.joint import INDICATORS, LAYOUTS
from junqi.search.posterior import domains, layouts
from junqi.search.sampling import supported


def targets(v):
    return sorted(
        {
            j
            for _, j in v.actions
            if j < 10 and j not in (1, 3) and v.board[j] == -13 and not v.moved[j]
        }
    )


def query(v, evidence):
    """A single pivot shared by all moves, picked before any private draw."""
    cells = targets(v)
    if not cells:
        return None
    options = supported(evidence)
    uncertain = [c for c in cells if 11 in options[c] and len(options[c]) > 1]
    if not uncertain:
        return None
    return max(
        uncertain, key=lambda c: (max(v.board[i] for i, j in v.actions if j == c), -c)
    )


def prior(net, evidence):
    ids = list(layouts(domains(evidence)))
    q = torch.zeros(len(LAYOUTS), dtype=torch.float64)
    q[ids] = net.prior[ids].double().softmax(0)
    return q


class Stratified:
    """A local, single-root systematic sample over feasible whole deployments."""

    def __init__(self, pivot, evidence, pred, probs):
        ids = probs.nonzero().flatten().tolist()
        ids.sort(key=lambda k: pivot not in LAYOUTS[k][1:])
        self.ids = ids
        self.cdf = tuple(accumulate(probs[ids].tolist()))
        self.offset = None
        self.index = 0
        # Keep all conditional officer odds from the engagement model.
        mass = (probs @ INDICATORS.double()).reshape(10, 3)
        rows = pred.double().clone()
        support = torch.tensor(evidence.features())[:10, 4:14]
        mobile = rows[:10, :10]
        mobile.clamp_min_(1e-30).mul_(support)
        mobile *= mass[:, :1] / mobile.sum(1, keepdim=True).clamp_min(1e-30)
        rows[:10, 10:] = mass[:, 1:]
        # A sum of disjoint softmax entries (or the final multiplication
        # by a conditional officer probability) can round a certain rank
        # slightly above one. The balanced sampler requires closed bounds.
        rows[:10].clamp_(0, 1)
        self.rows = rows.tolist()

    def draw(self, rng):
        if self.index >= 4:
            raise ValueError("expected four root draws")
        if self.offset is None:
            self.offset = rng.random()
        value = ((self.offset + self.index / 4) % 1) * self.cdf[-1]
        self.index += 1
        k = bisect_right(self.cdf, value, hi=len(self.ids) - 1)
        return LAYOUTS[self.ids[k]]


def propose(net, v, evidence, pred, *, prior_only):
    pivot = query(v, evidence)
    if pivot is None:
        return None
    probs = prior(net, evidence) if prior_only else distribution(net, v.history)
    return Stratified(pivot, evidence, pred, probs)
