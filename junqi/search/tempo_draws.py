"""Stratified policy draws. Keep the same random quantile for a pair of root moves."""

from functools import lru_cache
from random import Random

import torch

from junqi.models.tempo_reply import inputs


@lru_cache(maxsize=128)
def levels(pairs, depth):
    if pairs < 1 or depth < 1:
        raise ValueError("need a live continuation")
    rng = Random((17523 << 20) + depth)
    q = [(i + rng.random()) / pairs for i in range(pairs)]
    rng.shuffle(q)
    return tuple(q)


def select(scores, quantiles):
    if len(scores) != len(quantiles) or any(not 0 <= q < 1 for q in quantiles):
        raise ValueError("invalid draw")
    # Sort each distribution separately. Coupling is by preference, never by
    # another hypothetical board's choice or by its possible piece identities.
    logits, order = scores.double().sort(dim=1, descending=True, stable=True)
    cdf = logits.softmax(1).cumsum(1)
    cdf /= cdf[:, -1:].clone()
    indices = (cdf <= torch.tensor(quantiles, dtype=cdf.dtype)[:, None]).sum(1)
    return order.gather(1, indices[:, None]).flatten().tolist()


class Draws:
    def __init__(self, policy):
        self.policy = policy

    @torch.no_grad()
    def advance(self, actor, sims):
        if len(sims) % 2:
            raise ValueError("unpaired continuation")
        live = [(i, s) for i, s in enumerate(sims) if not s.game.is_terminal()]
        if not live:
            return
        # Preserve the original slots when one member of a pair has finished.
        q = [levels(len(sims) // 2, len(s.prefix))[i // 2] for i, s in live]
        views = [s.decision() for _, s in live]
        indices = select(self.policy(inputs(actor, views)), q)
        for (_, s), v, k in zip(live, views, indices, strict=True):
            s.move(v.actions[k])
