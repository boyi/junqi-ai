"""Price the defence using public threats and paired rollouts on sampled armies."""

from dataclasses import dataclass
from math import log

import numpy as np
import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES
from junqi.models import rival
from junqi.search import outlast
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after
from junqi.search.rival_draws import draws
from junqi.search.sampling import supported
from junqi.search.tree import Simulation, estimates

MARGIN = 0.03
MODES = ("always", "risk", "rollout", "learned")
WIDTH = 14


def choose(actor, v):
    prior = neural_prior(actor, v)
    return v.actions[prior.index(max(prior))]


@torch.no_grad()
def rollout(actor, v, q):
    """Compare the same two moves across eight posterior samples.

    Each simulated player's action sees only that player's observation.
    No selection among root moves inside a sampled world.
    """
    sims = []
    for b in draws(actor.search, v):
        for m in (q.old, q.move):
            s = Simulation(b, v.history)
            s.move(m)
            sims.append(s)
    for ply in range(3):
        for i, sim in enumerate(sims):
            if sim.game.is_terminal():
                continue
            u = sim.decision()
            m = choose(actor, u)
            if ply == 1 and i % 2:
                m = outlast.follow(actor, u, m, q.extra)
            sim.move(m)
    values = np.array(list(estimates(actor.search, sims))).reshape(-1, 2)
    gains = values[:, 1] - values[:, 0]
    return float(gains.mean()), float(gains.std()), float(values[:, 0].mean())


def contacts(actor, net, v, q):
    b = after(list(v.board), *q.old)
    history = v.history + ((0, *q.old, 0, b[q.old[1]], -1, -1),)
    moves, features = rival.encode(actor.search, b, history, v.quiet + 1)
    mass = rival.predict(net, moves, features)
    return b, moves, mass


@torch.no_grad()
def encode(actor, net, v, q):
    outlast.active.p.check(v)
    known = supported(Evidence(v.history))
    b, actions, weights = contacts(actor, net, v, q)
    danger = trade = own_turn = fail = 0.0
    for (_, j), row in zip(actions, weights.tolist(), strict=True):
        if j in BASES or not 1 <= b[j] <= 10:
            continue
        for r, w in enumerate(row, 1):
            result = combat(r, b[j])
            if result in (1, 3):
                danger += w
                own_turn += w * (j == q.old[1])
                trade += w * (result == 3)
            elif result == 2:
                fail += w
    delta, deviation, score = rollout(actor, v, q)
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    price = log(max(1e-7, prior[q.move])) - log(max(1e-7, prior[q.old]))
    enemies = sum(i not in BASES and min(rs) <= 10 for i, rs in known.items())
    x = [
        danger,
        delta,
        trade,
        own_turn,
        fail,
        deviation,
        score,
        min(enemies, 8) / 8,
        min(q.choices, 10) / 10,
        max(-1, min(1, price / 6)),
        v.quiet / 65,
        q.extra,
        v.board[q.old[0]] / 10,
        q.old[0] == q.move[0],
    ]
    if len(x) != WIDTH or not np.isfinite(x).all():
        raise ValueError("invalid features")
    return list(map(float, x))


def design(features):
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all():
        raise ValueError("invalid design")
    return np.column_stack([np.ones(len(x)), x])


def fit(features, differences):
    # A small number of paired returns. Shrink both slopes and bias towards zero.
    x = design(features)
    y = np.asarray(differences, dtype=float)
    if not len(x) or y.shape != (len(x),) or not np.all(np.abs(y) <= 1):
        raise ValueError("invalid paired scores")
    return np.linalg.solve(x.T @ x + 4.0 * np.eye(x.shape[1]), x.T @ y)


def decide(mode, x, weights=None):
    if mode == "always":
        return True
    if mode == "risk":
        return x[0] >= 0.25
    if mode == "rollout":
        return x[1] > MARGIN
    if mode != "learned" or weights is None:
        raise ValueError("missing decision rule")
    return bool((design([x]) @ weights)[0] > MARGIN)


@dataclass
class Gate:
    net: object
    weights: object
    mode: str = "learned"

    def __call__(self, actor, v, q):
        return decide(self.mode, encode(actor, self.net, v, q), self.weights)
