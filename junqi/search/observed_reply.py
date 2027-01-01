"""Forecast the opponent after our public move, integrating over complete unseen armies."""

from collections import Counter
from math import fsum

import torch

from junqi.envs.game import rotate
from junqi.models import tempo_reply
from junqi.models.choice_belief import distribution
from junqi.search import matched
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation

NAMES = ("old", "always", "distill", "soft", "uniform")


def worlds(base, v, event, count):
    """Condition on the result as well as the move. The next action is not an input."""
    check(v)
    s, i, j, c, a, b = event
    if s or (i, j) not in v.actions or c not in range(4):
        raise ValueError("need our own nonwinning event")
    history = (*v.history, (0, i, j, c, v.board[i], a, b))
    evidence = Evidence(history, stable_sampling=True)
    pred = base.actor.search.distribution(evidence, history)
    layout = distribution(base.base.nets, history)
    # Sample from updated constraints. Each board must still explain the
    # pre-move observation. Then replay the latest public event as a check.
    sampled = matched.complete(
        v, Sampler(evidence, pred.tolist()), layout.tolist(), seed=17509, count=count
    )
    for board in sampled:
        sim = Simulation(board, v.history)
        sim.move((i, j))
        if sim.prefix[-1] != tuple(event):
            raise ValueError("incompatible last move")
        if not sim.game.is_terminal():
            yield sim.decision()


def pool(views, probabilities):
    """Rotate each target back to the observer. Legal moves can differ across worlds."""
    mass = Counter()
    for v, scores in zip(views, probabilities.tolist(), strict=True):
        for m, p in zip(v.actions, scores[: len(v.actions)], strict=True):
            mass[rotate(m, 1)] += p
    scale = fsum(mass.values())
    if not scale > 0:
        raise ValueError("empty forecast")
    return {m: p / scale for m, p in mass.items()}


@torch.no_grad()
def predict(base, model, v, event, *, count=16):
    views = list(worlds(base, v, event, count))
    if not views:
        return None
    data = tempo_reply.inputs(base.actor, views)
    old = data.reply if len(v.history) < 2 else data.fast
    new = model(data)
    lengths = torch.tensor([len(z.actions) for z in views])
    uniform = torch.arange(data.fast.size(1))[None, :] < lengths[:, None]
    scores = [
        old.softmax(1),
        data.reply.softmax(1),
        new.softmax(1),
        (new / 2.5).softmax(1),
        uniform / lengths[:, None],
    ]
    return {name: pool(views, p) for name, p in zip(NAMES, scores, strict=True)}


def initial():
    return dict.fromkeys(NAMES, 1 / len(NAMES))


def mixture(before, choices):
    mass = Counter()
    for name in NAMES:
        for m, p in choices[name].items():
            mass[m] += p * before[name]
    return dict(mass)


def update(before, choices, observed):
    """Reset between games. Keep a five percent allowance for changing styles."""
    masses = {name: before[name] * choices[name].get(observed, 0) for name in NAMES}
    total = fsum(masses.values())
    if not total:
        return before
    return {name: 0.95 * p / total + 0.05 / len(NAMES) for name, p in masses.items()}
