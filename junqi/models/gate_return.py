"""Estimate the paired change in terminal score from a masked exchange decision."""

import json
from dataclasses import dataclass
from math import fsum, log
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import neural_prior
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.riposte import belief
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation
from junqi.training.branches import finish

BATCH_SIZE = 12


def worlds(v, e, rows, count, seed):
    """Mix neural estimates with uniform support, then enforce the army stock."""
    weights = []
    for token in ORIGINS:
        pos = e.location.get(token)
        if pos is None:
            weights.append([1.0] * 12)
        else:
            dist = rows[pos]
            weights.append(
                [0.8 * dist.get(k, 0.0) + 0.2 / len(dist) for k in range(1, 13)]
            )
    rng = Random(seed)
    sampler = Sampler(e, weights)
    for _ in range(count):
        b = opening(v)
        for i, r in sampler.draw(rng).items():
            b[i] = -r
        yield b


@torch.no_grad()
def rollout(actor, v, actions, armies):
    """Score every root action against each identical draw under masked greedy play."""
    sims = []
    for b in armies:
        for m in actions:
            s = Simulation(b, v.history)
            if s.decision() != v:
                raise ValueError("different public information")
            s.move(m)
            sims.append(s)
    if not sims:
        raise ValueError("empty batch")
    values = finish(actor, sims)
    n = len(actions)
    return [fsum(values[k::n]) * n / len(values) for k in range(n)]


@torch.no_grad()
def features(actor, v, old, offer):
    check(v)
    e = Evidence(v.history, stable_sampling=True)
    known = supported(e)
    rows = belief(actor.search, v, e, known)
    i, j = old
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))

    # Expected counts, without assuming independence between enemy tokens.
    def count(cells):
        return fsum(rows[x].get(1, 0.0) for x in cells)

    alt = offer.move
    scores = rollout(actor, v, [old, alt], worlds(v, e, rows, BATCH_SIZE, 19721))
    return [
        len(v.history) / 100,
        int(v.board[i] == 10),
        fsum(p for r, p in rows[j].items() if 7 <= r <= 9),
        max(known[j]) / 12,
        count(offer.opened),
        count(set(offer.before) - {j}),
        count(offer.remaining),
        int(any(v.moved[x] for x in offer.opened)),
        len(offer.before),
        int(alt[0] == i),
        v.board[alt[0]] / 10,
        log((prior[alt] + 1e-6) / (prior[old] + 1e-6)),
        scores[0],
        scores[1] - scores[0],
    ]


SCALE = 1000000


@dataclass(frozen=True)
class Model:
    weights: tuple
    bias: int

    def predict(self, x):
        return (
            self.bias + fsum(w * y for w, y in zip(self.weights, x, strict=True))
        ) / SCALE

    def __call__(self, actor, v, old, offer):
        return self.predict(features(actor, v, old, offer)) > 0.05

    @classmethod
    def load(cls, path=Path("configs/gate197.json")):
        data = json.loads(Path(path).read_text())
        return cls(tuple(data["weights"]), data["bias"])


def pick(scores, offers):
    """Require positive paired gains in both batches. Break ties by prior order."""
    if len(scores) != 2 or any(len(row) != len(offers) + 1 for row in scores):
        raise ValueError("two matched batches required")

    def rank(k):
        # Every score is the mean of BATCH_SIZE games worth 0, 1 or 2
        # half-points. Recover the integers before subtracting or breaking ties.
        gains = [
            round(row[k + 1] * (2 * BATCH_SIZE)) - round(row[0] * (2 * BATCH_SIZE))
            for row in scores
        ]
        return min(gains), sum(gains)

    winner = max(range(len(offers)), key=rank)
    if rank(winner)[0] > 0 and rank(winner)[1] >= 4:
        return offers[winner]


@torch.no_grad()
def select(actor, v, old):
    from junqi.search.gate_trade import alternatives

    pool = alternatives(v, old)
    if not pool:
        return
    best = min(len(o.remaining) for o in pool)
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    candidates = sorted(
        (o for o in pool if len(o.remaining) == best), key=lambda o: -prior[o.move]
    )[:24]
    e = Evidence(v.history, stable_sampling=True)
    rows = belief(actor.search, v, e, supported(e))
    actions = [old] + [o.move for o in candidates]
    trials = [
        rollout(actor, v, actions, worlds(v, e, rows, BATCH_SIZE, seed))
        for seed in (19721, 19722)
    ]
    return pick(trials, candidates)


def identified(actor, v, old):
    from junqi.search.gate_trade import confirmed

    if confirmed(v, old):
        return select(actor, v, old)
