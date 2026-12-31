"""Avoid a proved loss even if only a subset of intruder ranks can be stopped."""

from dataclasses import dataclass
from math import fsum

from junqi._engine import flank_cover
from junqi.agents.inference import probabilities
from junqi.envs.game import BASES, Action, View, reconstruct, rotate
from junqi.models.policy import load_actor
from junqi.search import intruder, tempo
from junqi.search.endgame import mobile
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import token_support


@dataclass(frozen=True)
class Pledge:
    previous: View
    move: Action
    token: int
    ranks: tuple[int, ...]
    remaining: int


@dataclass(frozen=True)
class Decision:
    move: Action
    pending: Pledge | tempo.Pending | None = None


def eligible(v):
    if not v.history or len(v.actions) < 2 or v.quiet > 64 or 9 in v.board:
        return False
    p, _, j, result, *_ = v.history[-1]
    return (
        p == 1
        and j >= 25
        and j not in BASES
        and result in (0, 1)
        and v.board[j] == -13
        and mobile(v.board, 0) <= 3
    )


def covers(d, move, cell, ranks, depth):
    mask = sum(1 << r for r in ranks)
    if depth == 3:
        v = d.v
        return flank_cover(v.board, d.masks, v.quiet, move, cell, mask)
    before = d.masks[cell]
    try:
        d.masks[cell] = mask
        return bool(d.check([move], 2, True))
    finally:
        d.masks[cell] = before


def rescue(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    same = Decision(old)
    if not eligible(v):
        return same
    d = Defence(v)
    depth = next((k for k in (2, 3) if d.check([old], k, False)), None)
    if depth is None or old in d.guard.wins:
        return same
    # A bounded search returning unknown is never a reason to switch.
    pool = d.check(v.actions, depth - 1, True) - {old}
    pool -= d.check(sorted(pool), depth, False)
    if pool:
        pool &= choices(v, guard=d.guard) - d.guard.hangs
    if not pool:
        return same
    cell = v.history[-1][2]
    ev = Evidence(v.history)
    token = ev.at[cell]
    weights = actor.search.distribution(ev, v.history)[ORIGINS.index(token)].tolist()
    order = sorted(d.guard.known[cell], key=lambda r: (-weights[r - 1], r))
    kept = {}
    for a in sorted(pool):
        group = ()
        for rank in order:
            # Reprove the whole group. Different single-rank defences may
            # require conflicting actions after the same public response.
            if covers(d, a, cell, (*group, rank), depth):
                group = (*group, rank)
        if group:
            kept[a] = group
    if not kept:
        return same
    scores = {
        a: (fsum(weights[r - 1] for r in group), len(group))
        for a, group in kept.items()
    }
    best = max(scores.values())
    move = intruder.select(actor, v, {a for a, s in scores.items() if s == best})
    return Decision(move, Pledge(v, move, token, tuple(sorted(kept[move])), depth - 1))


def resume(actor, v, old, plan):
    check(v)
    if old not in v.actions or plan.remaining not in (1, 2):
        raise ValueError("invalid defence")
    d = Defence(v)
    past = d.past(1)
    if past is None or past[0].v != plan.previous or past[1] != plan.move:
        raise ValueError("stale flank plan")
    k = plan.remaining
    pool = d.check(v.actions, 1, True) if k == 2 else set(v.actions)
    full = d.check(sorted(pool), k, True)
    e = Evidence(v.history)
    e.options[plan.token] &= set(plan.ranks)
    try:
        support = token_support(e)
    except ValueError:
        # An observed move or combat ruled out every protected rank.
        # We still owe one unconditional turn after a three-turn pledge.
        if k == 1 or old in pool:
            return Decision(old)
        if not pool:
            raise ArithmeticError("missing unconditional continuation")
        return Decision(intruder.select(actor, v, pool))
    masks = d.masks[:]
    for cell, token in e.at.items():
        d.masks[cell] = sum(1 << r for r in support[token])
    allowed = full or d.check(sorted(pool), k, True)
    if not allowed and k == 2:
        # The only exception to unconditional safety is a unique way out
        # with a two-turn proof for all ranks we promised to defend.
        held = d.check(v.actions, k, True)
        d.masks = masks
        escape = set(v.actions) - d.check(v.actions, k, False)
        if len(escape) == 1:
            allowed = escape & held
    if not allowed:
        raise ArithmeticError("missing flank continuation")
    move = old if old in allowed else intruder.select(actor, v, allowed)
    pending = Pledge(v, move, plan.token, plan.ranks, k - 1) if k > 1 else None
    return Decision(move, pending)


def decide(actor, v, old, pending=None):
    if isinstance(pending, Pledge):
        return resume(actor, v, old, pending)
    q = tempo.decide(actor, v, old, pending)
    if pending or q.pending:
        return Decision(q.move, q.pending)
    return rescue(actor, v, q.move)


class FlankPlayer:
    """Each seat keeps only its own pending decision, reset at game start."""

    def __init__(self, path):
        self.actor = load_actor(path)

    def step(self, own, side, first, events, pending=None):
        v = reconstruct(own, side, first, events)
        p = probabilities(self.actor, v)
        q = decide(self.actor, v, v.actions[p.index(max(p))], pending)
        return rotate(q.move, side), q.pending
