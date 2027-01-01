"""Prevention one move before a quiet pursuit runs our officers out of safe squares."""

import torch

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct
from junqi.search import margin, proven_rescue, pursuit
from junqi.search.clean_capture import conceded, threats
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.rescue import Defence
from junqi.search.sampling import opening


def traps(g, m, *, pressures=False):
    """Enemy quiet replies after which every quiet response concedes an officer.

    A conservative screen, not a forced loss. Attacking may still save the game.
    Retain the previous rank sets, even when movement would narrow them.
    """
    if not any(min(rs) >= 6 and max(rs) <= 9 for rs in g.known.values()):
        return set()
    b = after(g.possible, *m)
    result = set()
    for i, j in moves(b, 1):
        if b[j]:
            continue
        c = after(b, i, j)
        ranks = g.known.copy()
        ranks[j] = ranks.pop(i)
        if not threats(c, ranks):
            continue
        if pressures:
            result.add((i, j))
            continue
        quiet = [a for a in moves(c, 0) if not c[a[1]]]
        if quiet and all(threats(after(c, *a), ranks) for a in quiet):
            result.add((i, j))
    return result


def burden(v, g, a):
    """Count plausible chases without a two-turn hold that covers the officers."""
    replies = traps(g, a, pressures=True)
    own = opening(v)
    h = [(*e[:4], *e[5:]) for e in v.history] + [(0, *a, 0, -1, -1)]
    uncovered = 0
    for reply in sorted(replies):
        w = reconstruct(own, 0, h[0][0], h + [(1, *reply, 0, -1, -1)])
        d = Defence(w)
        options = [
            m
            for m in w.actions
            if not w.board[m[1]] and m in d.guard.allowed and not conceded(d.guard, m)
        ]
        if not options or not d.check(options, 2, True):
            uncovered += 1
    return uncovered, len(replies)


@torch.no_grad()
def prevent(actor, v, m, *, anticipate=False):
    if not margin.eligible(v, m, whole=True):
        return
    e = Evidence(v.history)
    g = Guard(v, e)
    if g.forced or g.danger or g.probes or conceded(g, m) or not traps(g, m):
        return
    rows = margin.forecast(actor, v, e, g, whole=True)
    limit = margin.exposed(g, rows, m)
    candidates = [
        a
        for a in v.actions
        if a != m
        and not v.board[a[1]]
        and a in g.allowed
        and not conceded(g, a)
        and margin.exposed(g, rows, a) <= limit
        and not traps(g, a)
    ]
    if not candidates:
        return
    safe = pursuit.screen(v, m, candidates)
    if safe:
        prior = neural_prior(actor, v)
        if anticipate:
            costs = {a: burden(v, g, a) for a in safe}
            best = min(costs.values())
            safe = {a for a, cost in costs.items() if cost == best}
        return max(
            (a for a in candidates if a in safe),
            key=lambda a: prior[v.actions.index(a)],
        )


class Player(proven_rescue.Player):
    def change(self, view, move):
        return prevent(self.actor, view, move)


class Combined(proven_rescue.Player):
    def change(self, view, move):
        return proven_rescue.alternative(
            self.actor, view, move, robust=True
        ) or prevent(self.actor, view, move)


class Buffer(proven_rescue.Player):
    def change(self, view, move):
        return prevent(self.actor, view, move, anticipate=True)
