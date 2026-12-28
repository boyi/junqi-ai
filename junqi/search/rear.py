"""Recheck a senior's blind attack using complete, compatible rear formations."""

from bisect import bisect_right
from itertools import accumulate
from random import Random
from zlib import crc32

import torch

from junqi._engine import raids
from junqi.envs.game import BASES
from junqi.models.formation import distribution
from junqi.search.clearance import opens_route
from junqi.search.horizon import permit
from junqi.search.joint import LAYOUTS, MINES, SHIELD
from junqi.search.paired import advance
from junqi.search.posterior import eligible
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation, estimates

WORLDS = 16


def proposals(v, first, guard, dist, prior):
    """Prefer a cheaper test of the same cell, then a route for the engineer."""
    i, j = first

    def order(m):
        a, b = m
        k = v.actions.index(m)
        if b == j:
            return (0, v.board[a], -prior[k], m)
        if a == i and opens_route(v.board, m, j):
            return (1, 0, -prior[k], m)
        return (2, -dist[k], -prior[k], m)

    pool = [
        m
        for m in v.actions
        if m != first
        and m in guard.allowed
        and m not in guard.losses | guard.hangs
        and m[1] not in BASES
        and (m[1] != j or v.board[m[0]] <= 6)
        and not (7 <= v.board[m[0]] <= 10 and m[1] < 10 and v.board[m[1]] == -13)
    ]
    for candidate in sorted(pool, key=order):
        if permit(v, guard, (first, candidate)):
            return candidate
    return None


def armies(v, ev, pred, probs, target, *, replica=0):
    """Stratify the systematic sample by mine status at the disputed cell."""
    tag = ("formation", replica) if replica else "formation"
    seed = crc32(str((v.board, v.history, tag)).encode())
    rng = Random(seed)
    sampler = Sampler(ev, [[round(x, 4) for x in row] for row in pred])
    ids = sorted(range(len(LAYOUTS)), key=lambda k: target in LAYOUTS[k][1:])
    weights = probs.tolist()
    cdf = list(accumulate(weights[k] for k in ids))
    shift = rng.random()
    for n in range(WORLDS):
        ix = bisect_right(cdf, (n + shift) * cdf[-1] / WORLDS)
        flag, *mines = LAYOUTS[ids[ix]]
        ranks = sampler.draw(rng, fixed={flag: 12, **dict.fromkeys(mines, 11)})
        initial = opening(v)
        for t, rank in ranks.items():
            initial[t] = -rank
        yield initial


def gains(actor, v, ev, pred, probs, actions, *, replica=0):
    """Both actions share the same draws. Compare averages before selecting."""
    sims = []
    risk = 0
    for initial in armies(v, ev, pred, probs, actions[0][1], replica=replica):
        now = list(v.board)
        for cell, token in ev.at.items():
            now[cell] = initial[token]
        old, new = raids(now, v.quiet, actions)
        risk += int(new) - int(old)
        for action in actions:
            s = Simulation(initial, v.history)
            s.move(action)
            sims.append(s)
    if risk > 0:
        return None
    changes = []
    for ply in range(2, 9):
        advance(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (4, 8):
            values = list(estimates(actor.search, sims))
            delta = sum(values[1::2]) - sum(values[::2])
            changes.append(delta / WORLDS)
    return changes


@torch.no_grad()
def reconsider(actor, v, ev, pred, guard, dist, prior):
    top = max(dist)
    first = v.actions[dist.index(top)]
    if dist.count(top) != 1 or not eligible(v, guard, first):
        return dist
    if hasattr(actor.search, "habit"):
        from junqi.search.habits import forecast

        probs = forecast(actor.search.formation, v, ev, actor.search.habit)
    else:
        # 052 always assumes a 50% chance of a fully protected flag.
        probs = distribution(actor.search.formation, v, ev) * (1 + 2 * SHIELD)
        probs /= probs.sum()
    conditional = getattr(actor.search, "conditional_rear", False)
    if not conditional and float(probs @ MINES[:, first[1]].double()) < 0.4:
        return dist
    other = proposals(v, first, guard, dist, prior)
    if other is None:
        return dist
    if conditional:
        from junqi.search.conditional import compare

        # Keep 054 reproducible. The optional confirmation path costs extra
        # only when the original batch would actually replace the move.
        for replica in range(3 if getattr(actor.search, "confirm_rear", False) else 1):
            band = compare(actor, v, ev, pred, probs, (first, other), replica=replica)
            if not all(point.accept for point in band):
                return dist
    else:
        delta = gains(actor, v, ev, pred, probs, (first, other))
        if not delta or min(delta) <= 0 or sum(delta) <= 0.02:
            return dist
    result = list(dist)
    a, b = map(v.actions.index, (first, other))
    result[a], result[b] = result[b], result[a]
    return result
