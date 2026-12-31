"""Matched hidden armies for one masked decision. No recorded opposition or future moves."""

from bisect import bisect_right
from itertools import accumulate
from math import fsum, nextafter
from random import Random
from zlib import crc32

import torch

from junqi.models.engagement import posterior
from junqi.models.shield import distribution
from junqi.search.evidence import Evidence
from junqi.search.joint import LAYOUTS
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.branches import finish

DRAWS = 8


def systematic(weights, count, rng):
    """A jittered grid over the CDF. Each stratum gets one independent draw."""
    if type(count) is not int or count < 1 or any(w < 0 for w in weights):
        raise ValueError("invalid strata")
    cdf = list(accumulate(weights))
    if not cdf or not 0 < cdf[-1] < float("inf"):
        raise ValueError("invalid total mass")
    order = list(range(count))
    rng.shuffle(order)
    for k in order:
        u = (k + rng.random()) / count
        yield bisect_right(cdf, min(u * cdf[-1], nextafter(cdf[-1], 0.0)))


@torch.no_grad()
def armies(search, v, *, seed, count=DRAWS):
    ev = Evidence(v.history, stable_sampling=True)
    pred = posterior(search, v, ev, search.distribution(ev, v.history))
    sampler = Sampler(ev, pred.tolist())
    layout = distribution(search.layout_net, v.history).tolist()
    return complete(v, sampler, layout, seed=seed, count=count)


def complete(v, sampler, layout, *, seed, count):
    """Match the remaining identities conditional on a joint rear layout."""
    # Never derive a random stream from a record ID, original opponent or game result.
    rng = Random(crc32(repr((seed, v.board, v.history)).encode()))
    result = []
    for index in systematic(layout, count, rng):
        flag, *mines = LAYOUTS[index]
        fixed = {flag: 12, **dict.fromkeys(mines, 11)}
        for _ in range(64):
            ranks = sampler.draw(rng, fixed=fixed)
            board = opening(v)
            for t, r in ranks.items():
                board[t] = -r
            try:
                sim = Simulation(board, v.history)
            except ValueError:
                continue
            if not sim.game.is_terminal() and sim.decision() == v:
                result.append(board)
                break
        else:
            raise ValueError("cannot reproduce this public history")
    return result


def starts(v, old, stage, boards):
    if old == stage or any(m not in v.actions for m in (old, stage)):
        raise ValueError("need distinct legal candidates")
    for board in boards:
        for m in (old, stage):
            sim = Simulation(board, v.history)
            if sim.game.is_terminal() or sim.decision() != v:
                raise ValueError("private observation changed")
            sim.move(m)
            yield sim


@torch.no_grad()
def fast(actor, v, old, stage, boards):
    sims = list(starts(v, old, stage, boards))
    scores = finish(actor, sims)
    return [(a, b) for a, b in zip(scores[::2], scores[1::2], strict=True)]


def gain(pairs):
    if not pairs or any(a not in (0, 0.5, 1) or b not in (0, 0.5, 1) for a, b in pairs):
        raise ValueError("invalid matched rewards")
    return fsum(b - a for a, b in pairs) / len(pairs)
