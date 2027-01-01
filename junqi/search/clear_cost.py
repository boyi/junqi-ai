"""Deny known forcing chases before the response, including higher estimated risk moves."""

from junqi.agents.inference import neural_prior
from junqi.search import cover_cost, margin, pursuit, pursuit_trap
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard


def clear(g, a, forcing):
    return not forcing & pursuit_trap.traps(g, a, pressures=True)


def beyond(actor, v, g, old, top, best):
    forcing = pursuit_trap.traps(g, old)
    if not forcing:
        raise ValueError("missing chase")
    if best and clear(g, best, forcing):
        return best
    options = [
        a
        for a in v.actions
        if a != old
        and not v.board[a[1]]
        and a in g.allowed
        and not conceded(g, a)
        and clear(g, a, forcing)
        and not pursuit_trap.traps(g, a)
    ]
    if not options:
        return best
    safe = pursuit.screen(v, old, options)
    if not safe:
        return best
    safe = pursuit.screen(v, top, safe)
    if not safe:
        return best
    rows = margin.forecast(actor, v, Evidence(v.history), g, whole=True)
    prior = neural_prior(actor, v)
    return min(
        (a for a in options if a in safe),
        key=lambda a: (margin.exposed(g, rows, a), -prior[v.actions.index(a)]),
    )


class Player(cover_cost.Player):
    def change(self, view, move):
        # Only expand after 163 has a legal pre-emption, never on a direct rescue.
        best = super().change(view, move)
        if not margin.eligible(view, move, whole=True):
            return best
        g = Guard(view, Evidence(view.history))
        if conceded(g, move):
            return best
        top = pursuit_trap.prevent(self.actor, view, move)
        if not top:
            return best
        return beyond(self.actor, view, g, move, top, best)
