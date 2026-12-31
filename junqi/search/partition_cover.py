"""Cover a short loss conditional on the opponent's own identity."""

from dataclasses import dataclass
from math import fsum, isfinite

from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, View
from junqi.search.blockade import feasible
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.pursuit import screen
from junqi.search.rescue import Defence
from junqi.search.sampling import opening
from junqi.search.shelter import threats

MODES = ("belief", "strict", "equal")


@dataclass(frozen=True)
class Danger:
    cell: int
    ranks: tuple[int, ...]
    support: tuple[int, ...]
    weight: float


@dataclass(frozen=True)
class Cover:
    root: View
    old: Action
    move: Action
    risks: tuple[Danger, ...]
    unavoidable: bool
    holds_three: bool

    def peak(self, mode):
        if mode not in MODES:
            raise ValueError("unknown defence policy")
        return max(
            self.risks,
            key=lambda x: (
                len(x.ranks) / len(x.support) if mode == "equal" else x.weight
            ),
        )

    def accept(self, mode):
        d = self.peak(mode)
        probability = len(d.ranks) / len(d.support) if mode == "equal" else d.weight
        return self.unavoidable or probability >= (0.5 if mode == "strict" else 0.25)


def partition(d, actor, conditions):
    """A disjunction of sufficient conditions. Never add overlapping weights."""
    v = d.v
    ev = Evidence(v.history)
    rows = actor.search.distribution(ev, v.history).tolist()
    avoid = ev.options.copy()
    risks = []
    for cell, bad in sorted(conditions.items()):
        token = ev.at[cell]
        support = tuple(sorted(d.guard.known[cell]))
        row = rows[ORIGINS.index(token)]
        total = fsum(row[r - 1] for r in support)
        if (
            not isfinite(total)
            or total <= 0
            or any(not isfinite(x) or x < 0 for x in row)
        ):
            raise ValueError("invalid rank weights")
        mass = fsum(row[r - 1] for r in bad) / total
        risks.append(Danger(cell, tuple(bad), support, mass))
        avoid[token] = set(support) - set(bad)
    # Include casualties in this matching too. No surviving assignment means
    # at least one of the conditional threats applies in every army.
    return tuple(risks), not feasible(avoid)


def pick(actor, v, pool):
    prior = neural_prior(actor, v)
    return max(
        (m for m in v.actions if m in pool), key=lambda m: prior[v.actions.index(m)]
    )


def propose(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original move")
    if len(v.actions) < 2 or v.quiet >= 66:
        return None
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or old in g.probes or d.check([old], 2, True):
        return None
    held = d.check(v.actions, 2, True)
    if not held:
        return None
    conditions = threats(d, old, 2)
    if not conditions:
        return None
    risks, unavoidable = partition(d, actor, conditions)
    if not unavoidable and all(
        x.weight < 0.25 and len(x.ranks) * 4 < len(x.support) for x in risks
    ):
        return None
    safe = screen(v, old, held)
    if not safe:
        return None
    longer = d.check(sorted(safe), 3, True)
    return Cover(
        v, old, pick(actor, v, longer or safe), risks, unavoidable, bool(longer)
    )


def finish(actor, v, old, cover):
    """One remaining enemy turn. Require a defence for every possible identity."""
    check(v)
    root = cover.root
    if (
        len(v.history) != len(root.history) + 2
        or v.history[:-2] != root.history
        or v.history[-2][:3] != (0, *cover.move)
        or v.history[-1][0] != 1
        or opening(v) != opening(root)
    ):
        raise ValueError("stale defence")
    if old not in v.actions:
        raise ValueError("illegal continuation")
    d = Defence(v)
    if d.check([old], 1, True):
        return old
    held = d.check(v.actions, 1, True)
    if not held:
        raise ArithmeticError("promised defence missing")
    allowed = held & d.guard.allowed
    return pick(actor, v, allowed or held)
