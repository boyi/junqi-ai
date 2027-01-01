"""Keep watching after a rejected rescue. At most one accepted change per game."""

from dataclasses import dataclass

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, reconstruct, rotate
from junqi.models import aftermath as model
from junqi.search import advance140, aftermath, margin, pursuit
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard

DANGER = 0.35
LIMIT = 4


@dataclass(frozen=True)
class Alert:
    move: Action
    before: tuple
    after: tuple


def eligible(v, m):
    return len(v.history) >= 8 and margin.eligible(v, m, whole=True)


def estimate(actor, nets, v, m):
    return model.estimate(nets, aftermath.encode(actor, v, m))["reply"]


@torch.no_grad()
def choose(actor, nets, v, m, *, before=None):
    if not eligible(v, m):
        return
    before = estimate(actor, nets, v, m) if before is None else before
    if before[1] < DANGER:
        return
    e = Evidence(v.history)
    g = Guard(v, e)
    if g.forced or g.danger or g.probes:
        return
    risk = margin.forecast(actor, v, e, g, whole=True)
    base = margin.exposed(g, risk, m)
    pool = [
        a
        for a in v.actions
        if a != m
        and not v.board[a[1]]
        and a[1] not in BASES
        and a in g.allowed
        and margin.exposed(g, risk, a) <= base
    ]
    if not pool:
        return
    priors = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    shortlist = sorted(pool, key=priors.get, reverse=True)[:LIMIT]
    safe = pursuit.screen(v, m, shortlist)
    # Preserve the original action order for identical priors and utilities.
    options = []
    for alt in shortlist:
        if alt not in safe:
            continue
        after = estimate(actor, nets, v, alt)
        if model.select([{"reply": before}, {"reply": after}], "guarded"):
            score, loss, home, away = after
            options.append(
                (
                    score + 0.10 * (away - home - loss),
                    Alert(alt, tuple(before), tuple(after)),
                )
            )
    if options:
        return max(options, key=lambda x: x[0])[1]


@torch.no_grad()
def backed(actor, v, old, new):
    """Require a strict reduction of immediate exposure anywhere on the board."""
    margin.check(v)
    e = Evidence(v.history)
    g = Guard(v, e)
    risk = margin.forecast(actor, v, e, g, whole=True)
    if margin.exposed(g, risk, new) + 1e-8 >= margin.exposed(g, risk, old):
        return False
    weakest = {i: {min(rs): 1} for i, rs in g.known.items() if max(rs) <= 9}
    return not margin.exposed(g, weakest, new)


class Watch:
    def __init__(self, base, nets, *, strict=False):
        self.strict = strict
        self.actor, self.base, self.nets = base.actor, base, nets

    @torch.no_grad()
    def step(self, own, seat, f, h, state=None):
        state = state or margin.State(advance140.State())
        raw, post = self.base.step(own, seat, f, h, state.base)
        if state.used:
            return raw, margin.State(post, True)
        v = reconstruct(own, seat, f, h)
        offer = choose(self.actor, self.nets, v, rotate(raw, seat))
        if (
            offer
            and state.base == post == advance140.State()
            and (
                not self.strict or backed(self.actor, v, rotate(raw, seat), offer.move)
            )
        ):
            raw = rotate(offer.move, seat)
        # A veto consumes a selected intervention. A low confidence
        # proposal does not stop us considering a later tactical threat.
        return raw, margin.State(post, offer is not None)
