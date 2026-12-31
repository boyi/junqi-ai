"""Choose a last-mover escape and commit to one public continuation."""

from dataclasses import dataclass

import torch

from junqi._engine import public_coverage
from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, View, reconstruct
from junqi.search.evidence import Evidence
from junqi.search.last_contact import last
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.sampling import opening
from junqi.search.tempo import DRAWS, draw
from junqi.search.tree import Simulation


@dataclass(frozen=True)
class Route:
    move: Action
    first: int
    upper: int
    covered: int
    replies: dict

    @property
    def width(self):
        return min(map(len, self.replies.values()), default=0)

    def stats(self):
        return [
            self.first.bit_count(),
            self.upper.bit_count(),
            self.covered.bit_count(),
            self.width,
        ]


@dataclass(frozen=True)
class Plan:
    root: View
    old: Route
    new: Route
    cause: str


def event(e):
    # Private history includes an extra own-rank field. The engine uses
    # the public tuple only, including both possible flag revelations.
    return (*e[:4], *e[5:])


def routes(v, rows, actions):
    check(v)
    raw = public_coverage(v.board, rows, v.quiet, actions)
    return [
        Route(m, a, b, c, {(tuple(x), tuple(y)): tuple(ans) for x, y, ans in replies})
        for m, (a, b, c, replies) in zip(actions, raw, strict=True)
    ]


@torch.no_grad()
def worlds(actor, v, seed=138):
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    p = actor.search.distribution(ev, v.history).tolist()
    rows = []
    for b in draw(v, ev, p, seed):
        sim = Simulation(b, v.history)
        if sim.game.is_terminal() or sim.decision() != v:
            raise ValueError("incompatible sampled formation")
        rows.append([1 << -b[ev.at[i]] if x < 0 else 0 for i, x in enumerate(v.board)])
    if len(rows) != DRAWS:
        raise ValueError("partial sample")
    return rows


def eligible(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    return (
        v.quiet < 68
        and not v.board[old[1]]
        and last(v, old)
        and sum(not v.board[j] for _, j in v.actions) > 1
    )


def improvement(before, after, wide):
    # Never trade away a world where the baseline could survive with
    # perfect information. Also preserve every one-turn survival.
    if before.first & ~after.first or before.upper & ~after.covered:
        return None
    if after.covered.bit_count() >= before.upper.bit_count() + 4:
        return "coverage"
    if (
        wide
        and before.covered.bit_count() == DRAWS
        and before.width == 1
        and after.width >= 2
    ):
        return "exits"
    return None


@torch.no_grad()
def propose(actor, v, old, *, wide=True):
    if not eligible(v, old):
        return None
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or g.probes or g.wins or d.check([old], 2, True):
        return None
    pool = [m for m in v.actions if m != old and not v.board[m[1]]]
    if d.check([old], 1, True):
        pool = sorted(d.check(pool, 1, True))
    # The 137 failures at K2 and K1 have a common two-reply refutation.
    lost = d.check(pool, 3, False) | d.check(pool, 2, False)
    pool = [m for m in pool if m not in lost]
    if not pool:
        return None
    rows = worlds(actor, v)
    before = routes(v, rows, [old])[0]
    if before.upper.bit_count() > DRAWS - 4 and not (
        wide and before.covered.bit_count() == DRAWS and before.width == 1
    ):
        return None
    possible = [a for a in routes(v, rows, pool) if improvement(before, a, wide)]
    if not possible:
        return None
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    recent = [e[2] for e in v.history[-8:] if not e[0]]

    def rank(a):
        return (a.covered.bit_count(), a.width, -recent.count(a.move[1]), prior[a.move])

    new = max(possible, key=rank)
    return Plan(v, before, new, improvement(before, new, wide))


def follow(actor, v, old, plan):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal continuation")
    if (
        len(v.history) != len(plan.root.history) + 2
        or v.history[:-2] != plan.root.history
        or v.history[-2][:3] != (0, *plan.new.move)
        or v.history[-1][0] != 1
        or opening(v) != opening(plan.root)
    ):
        raise ValueError("unexpected continuation")
    observation = tuple(map(event, v.history[-2:]))
    allowed = plan.new.replies.get(observation)
    if not allowed or old in allowed:
        return old
    if not set(allowed) <= set(v.actions):
        raise ValueError("illegal witness")
    d = Defence(v)
    safe = d.check(allowed, 1, True)
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    return max(sorted(safe or allowed), key=prior.get)


def refuted(choice):
    """Reject a plan before moving if it can force us to play a proven loss."""
    v = choice.root
    h = list(map(event, v.history))
    own = opening(v)
    for events, allowed in choice.new.replies.items():
        u = reconstruct(own, 0, h[0][0], h + list(events))
        other = set(u.actions) - set(allowed)
        if not other:
            continue
        d = Defence(u)
        # Every stored option has a refutation within two enemy moves.
        # An alternative without that proof may still lose.
        if len(d.check(allowed, 2, False)) == len(allowed) and other - d.check(
            sorted(other), 2, False
        ):
            return True
    return False
