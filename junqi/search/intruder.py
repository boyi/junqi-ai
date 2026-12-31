"""Two enemy turns of cover against the last intruder at an exposed flag."""

from dataclasses import dataclass
from math import fsum

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import Action, View, reconstruct, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import token_support

MIN_GAIN = 0.25


@dataclass(frozen=True)
class Cover:
    previous: View
    move: Action
    token: int
    ranks: tuple[int, ...]


@dataclass(frozen=True)
class Decision:
    move: Action
    plan: Cover | None = None
    saved: tuple[int, ...] = ()
    mass: float = 0.0


def eligible(v):
    if len(v.actions) < 2 or 9 in v.board or not v.history:
        return False
    away, _, j, result, *_ = v.history[-1]
    return away == 1 and j >= 45 and result in (0, 1) and v.board[j] == -13


def losses(proof, j, ranks, moves):
    original = proof.masks[j]
    out = {m: set() for m in moves}
    try:
        for r in ranks:
            proof.masks[j] = 1 << r
            for m in proof.check(moves, 2, False):
                out[m].add(r)
    finally:
        proof.masks[j] = original
    return out


def certificates(d, j, danger, pool):
    """A loss needs a forcing line. Every retained rank needs a shared defence."""
    ranks = d.guard.known[j]
    mask = d.masks[j]
    for move, lost in losses(d, j, ranks, pool).items():
        if not lost < danger:
            continue
        kept = tuple(sorted(ranks - lost))
        try:
            d.masks[j] = sum(1 << r for r in kept)
            holds = d.check([move], 2, True)
        finally:
            d.masks[j] = mask
        if holds and not d.check([move], 3, False):
            yield move, kept, tuple(sorted(danger - lost))


def select(actor, v, moves):
    if len(moves) == 1:
        return next(iter(moves))
    prior = neural_prior(actor, v)
    return max(
        (m for m in v.actions if m in moves), key=lambda m: prior[v.actions.index(m)]
    )


def resume(actor, v, old, plan):
    """Prefer unconditional safety. Condition the original token even if it died."""
    d = Defence(v)
    past = d.past(1)
    if past is None or past[0].v != plan.previous or past[1] != plan.move:
        raise ValueError("stale cover plan")
    if d.check([old], 1, True):
        return old
    held = d.check(v.actions, 1, True)
    if held:
        return select(actor, v, held)
    e = Evidence(v.history)
    e.options[plan.token] &= set(plan.ranks)
    try:
        supported = token_support(e)
    except ValueError:
        # This reply has ruled out every rank covered by our earlier proof.
        return old
    for cell, token in e.at.items():
        d.masks[cell] = sum(1 << r for r in supported[token])
    if d.check([old], 1, True):
        return old
    held = d.check(v.actions, 1, True)
    if not held:
        raise ArithmeticError("missing certified continuation")
    return select(actor, v, held)


def decide(actor, v, old, plan=None, *, uniform=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if plan is not None:
        return Decision(resume(actor, v, old, plan))
    default = Decision(old)
    if not eligible(v):
        return default
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or old in g.probes or d.check([old], 2, True):
        return default
    j = v.history[-1][2]
    ranks = g.known[j]
    danger = losses(d, j, ranks, [old])[old]
    if not danger:
        return default
    e = Evidence(v.history)
    token = e.at[j]
    weights = (
        [1.0] * 12
        if uniform
        else actor.search.distribution(e, v.history)[ORIGINS.index(token)].tolist()
    )
    total = fsum(weights[r - 1] for r in ranks)

    def mass(group):
        return fsum(weights[r - 1] for r in group) / total

    if not total or mass(danger) < MIN_GAIN:
        return default
    pool = sorted(choices(v, guard=g) - g.hangs - {old})
    # Never introduce a possible immediate loss, even outside the certificate.
    pool = sorted(d.check(pool, 1, True))
    options = {}
    for m, kept, saved in certificates(d, j, danger, pool):
        gain = mass(saved)
        if gain >= MIN_GAIN:
            options[m] = Decision(m, Cover(v, m, token, kept), saved, gain)
    if not options:
        return default
    best = max(o.mass for o in options.values())
    return options[select(actor, v, {m for m, o in options.items() if o.mass == best})]


class IntruderPlayer:
    """Start each game with None. Pass only this side's returned plan back."""

    def __init__(self, path):
        self.actor = load_actor(path)

    def step(self, own, side, first, events, plan=None):
        v = reconstruct(own, side, first, events)
        p = probabilities(self.actor, v)
        result = decide(self.actor, v, v.actions[p.index(max(p))], plan)
        return rotate(result.move, side), result.plan
