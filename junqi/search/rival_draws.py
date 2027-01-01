"""Matched draws from public evidence. Actual opponent ranks are never an input."""

from random import Random
from zlib import crc32

import torch

from junqi.agents.inference import probabilities
from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.engagement import posterior
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation

DRAWS = 8


@torch.no_grad()
def draws(search, v, count=DRAWS):
    check(v)
    e = Evidence(v.history, stable_sampling=True)
    dist = posterior(search, v, e, search.distribution(e, v.history))
    sampler = Sampler(e, dist.tolist())
    # Neither player ID, referee's board, future outcomes nor candidate action.
    rng = Random(crc32(repr((147, v.board, v.history)).encode()))
    for _ in range(count):
        b = opening(v)
        for token, r in sampler.draw(rng).items():
            b[token] = -r
        s = Simulation(b, v.history)
        if s.game.is_terminal() or s.decision() != v:
            raise ValueError("inconsistent sampled opponent")
        yield b


def choose(actor, v):
    p = probabilities(actor, v)
    return v.actions[p.index(max(p))]


@torch.no_grad()
def responses(actor, v, choices, count=DRAWS, *, verify=False):
    if not choices or any(m not in v.actions or v.board[m[1]] for m in choices):
        raise ValueError("expected quiet moves")
    for b in draws(actor.search, v, count):
        row = []
        for m in choices:
            sim = Simulation(b, v.history)
            sim.move(m)
            if sim.game.is_terminal():
                row.append(None)
                continue
            u = sim.decision()
            a = choose(actor, u)
            if verify:
                h = [reverse((*e[:4], *e[5:])) for e in sim.history]
                other = reconstruct(
                    private_setup(b, 1)[::-1], 0, 1 ^ sim.history[0][0], h
                )
                if u != other or choose(actor, other) != a:
                    raise ValueError("rotated opponent differs")
            i, j = rotate(a, 1)
            # Only summarize the hypothetical response. Do not expose a
            # sampled or actual identity to the policy controlling our side.
            sim.move(a)
            row.append((i, j, sim.history[-1][3]))
        yield row
