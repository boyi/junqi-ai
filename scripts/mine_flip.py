"""Replay the same public history with a mine and a non-mine on the target."""

from random import Random

from junqi.agents.inference import probabilities
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation


def worlds(v, j, seed):
    ev = Evidence(v.history, stable_sampling=True)
    ranks = Guard(v, ev).known[j]
    if v.moved[j] or ev.at[j] != j or 11 not in ranks or len(ranks) < 2:
        raise ValueError("need an unmoved uncertain target")
    sampler = Sampler(ev, [[1.0] * 12 for _ in ORIGINS])
    rng = Random(seed)
    for rank in (11, min(ranks - {11})):
        for _ in range(20):
            army = sampler.draw(rng, fixed={j: rank})
            board = [-army.get(i, 0) for i in range(30)] + opening(v)[30:]
            if board[j] != -rank:
                raise ValueError("wrong target")
            try:
                s = Simulation(board, v.history)
            except ValueError:
                continue
            if not s.game.is_terminal() and s.decision() == v:
                yield board, s.decision()
                break
        else:
            raise ValueError("could not replay alternate army")


def verify(actor, v, move, seed):
    dist = probabilities(actor, v)
    if v.actions[dist.index(max(dist))] != move:
        raise ValueError("unexpected move")
    for _, other in worlds(v, move[1], seed):
        if probabilities(actor, other) != dist:
            raise ValueError("hidden target changed distribution")
