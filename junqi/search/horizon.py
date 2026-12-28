"""Compare two public proposals on shared armies before changing the 045 move."""

import torch

from junqi._engine import raids
from junqi.envs.game import BASES
from junqi.models.outcome import features
from junqi.search.advantage import shortlist, skips_capture
from junqi.search.balanced import assignments
from junqi.search.evidence import ORIGINS
from junqi.search.paired import advance
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import opening
from junqi.search.tree import Simulation


def estimate(net, sims):
    live = [s for s in sims if not s.game.is_terminal()]
    estimates = []
    if live:
        x = [features(*s.game.get_global_state()) for s in live]
        estimates = net(torch.tensor(x, dtype=torch.float32)).sigmoid().tolist()
    it = iter(estimates)
    return [
        (1 + s.game.get_rewards()[0]) / 2 if s.game.is_terminal() else next(it)
        for s in sims
    ]


@torch.no_grad()
def rollouts(actor, v, ev, pred, actions, tag, observe):
    """Observe both continuations in every world at plies four and eight."""
    try:
        draws = assignments(v, ev, pred, tag=tag, count=8)
    except ArithmeticError:
        return None
    sims = []
    risk = 0
    for ranks in draws:
        initial = opening(v)
        for cell, rank in zip(ORIGINS, ranks, strict=True):
            initial[cell] = -rank
        now = list(v.board)
        for cell, token in ev.at.items():
            now[cell] = initial[token]
        old, new = raids(now, v.quiet, actions)
        risk += int(new) - int(old)
        for move in actions:
            s = Simulation(initial, v.history)
            s.move(move)
            sims.append(s)
    if risk > 0:
        return None
    summaries = []
    for ply in range(2, 9):
        advance(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (4, 8):
            summaries.append(observe(sims))
    return summaries


def compare(actor, v, ev, pred, actions, tag):
    """Compare means. Never maximize separately per world."""

    def gain(sims):
        scores = estimate(actor.search.outcome, sims)
        a, b = scores[::2], scores[1::2]
        return sum(y - x for x, y in zip(a, b, strict=True)) / len(a)

    gains = rollouts(actor, v, ev, pred, actions, tag, gain)
    return None if not gains else sum(gains) / len(gains)


def permit(v, guard, actions):
    if (
        guard.forced
        or guard.danger
        or v.quiet >= 24
        or skips_capture(v, guard, actions)
    ):
        return False
    if any(j in BASES for _, j in actions) or not set(actions) <= choices(
        v, guard=guard
    ):
        return False
    proof = Defence(v, guard)
    return not proof.check(actions, 3, False) and not proof.alternatives(actions[1])


def reconsider(actor, v, ev, guard, pred, other, dist, alternative):
    top = max(dist)
    # Swapping one of several tied maxima can select an untested third move.
    if dist.count(top) != 1:
        return dist
    first = v.actions[dist.index(top)]
    if alternative is not None and first != alternative:
        actions = (first, alternative)
        if not permit(v, guard, actions):
            return dist
    else:
        actions = shortlist(v, guard, dist)
        if not actions or skips_capture(v, guard, actions):
            return dist
    for rows, tag in ((pred, "outcome"), (other, "outcome-check")):
        gain = compare(actor, v, ev, rows, actions, tag)
        if gain is None or gain <= 0:
            return dist
    result = list(dist)
    a, b = map(v.actions.index, actions)
    result[a], result[b] = result[b], result[a]
    return result
