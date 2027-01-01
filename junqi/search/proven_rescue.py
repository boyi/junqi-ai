"""Keep 140's plans. Change a quiet move only to remove a proven clean capture."""

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, margin, pursuit
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard


@torch.no_grad()
def alternative(actor, v, m, *, robust=False, select=None):
    if not margin.eligible(v, m, whole=True):
        return
    e = Evidence(v.history)
    g = Guard(v, e)
    if not conceded(g, m) or g.forced or g.probes or g.danger:
        return
    rows = margin.forecast(actor, v, e, g, whole=True)
    limit = margin.exposed(g, rows, m) / 2
    quiet = [
        a
        for a in v.actions
        if a != m
        and not v.board[a[1]]
        and a in g.allowed
        and not conceded(g, a)
        and margin.exposed(g, rows, a) <= limit
    ]
    if not quiet:
        return
    safe = pursuit.screen(v, m, quiet)
    if safe:
        prior = neural_prior(actor, v)
        if robust:
            # Keep an alternative immune even to the strongest compatible officer
            # whenever one survives the same checks. A single rank per origin
            # is an upper bound, not a hypothetical full enemy deployment.
            worst = {
                i: {max(officers): 1.0}
                for i, ranks in g.known.items()
                if (officers := [r for r in ranks if 6 <= r <= 9])
            }
            safe = {a for a in safe if not margin.exposed(g, worst, a)} or safe
        return choose(v, g, m, quiet, safe, prior, select)


def choose(v, g, old, candidates, safe, prior, select):
    # Keep action order on ties. No previously rejected move can enter the shortlist.
    ranked = sorted(
        (a for a in candidates if a in safe),
        key=lambda a: prior[v.actions.index(a)],
        reverse=True,
    )
    if select is None:
        return ranked[0]
    move = select(v, g, old, tuple(ranked))
    if move is not None and move not in ranked:
        raise ValueError("outside screened candidates")
    return move


class Player:
    def __init__(self, base):
        self.base, self.actor = base, base.actor

    def change(self, view, move):
        return alternative(self.actor, view, move)

    @torch.no_grad()
    def step(self, own, seat, first, events, pending=None):
        before = pending or advance140.State()
        raw, after = self.base.step(own, seat, first, events, before)
        if before == after == advance140.State():
            v = reconstruct(own, seat, first, events)
            action = self.change(v, rotate(raw, seat))
            if action:
                raw = rotate(action, seat)
        return raw, after
