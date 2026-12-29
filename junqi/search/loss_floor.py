"""Require a likely sacrifice to clear the same value floor on its own."""

import torch

from junqi.models.conversion import features
from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.guard import Guard
from junqi.search.secure_draw import decide


@torch.no_grad()
def sacrifice(search, v, m):
    ev = Evidence(v.history, stable_sampling=True)
    known = Guard(v, ev).known
    i, j = m
    losing = [r for r in sorted(known[j]) if combat(v.board[i], r) == 2]
    if not losing:
        return 0.0, None
    rows = posterior(search, v, ev, search.distribution(ev, v.history))
    row = rows[ORIGINS.index(ev.at[j])].tolist()
    total = sum(row[r - 1] for r in sorted(known[j]))
    if total <= 0:
        raise ValueError("empty target posterior")
    chance = sum(row[r - 1] for r in losing) / total
    x = features(v, m, 2, ev, known)
    _, d, w = search.conversion(torch.tensor([x])).softmax(1)[0].tolist()
    return chance, w + 0.5 * d


def reconsider(search, v, result, prior):
    old = v.actions[result.index(max(result))]
    chosen = decide(search, v, old, prior)
    if chosen == old:
        return result
    if v.board[chosen[1]]:
        chance, value = sacrifice(search, v, chosen)
        if chance >= 0.5 and value < 0.60:
            return result
    return [float(m == chosen) for m in v.actions]
