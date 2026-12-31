"""Compare two attackers before the three-move cut. No shared policy mutations."""

from copy import copy
from typing import NamedTuple

import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.models.ambush import inputs
from junqi.models.priority import infer
from junqi.search.ambush_guard import Warning, refutation
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices

MODES = ("slot", "even", "learned", "guarded")


class Proposal(NamedTuple):
    move: tuple[int, int]
    value: float
    share: float
    warning: Warning | None


def candidates(actor, nets, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference")
    i, j = old
    if not (
        7 <= v.board[i] <= 9
        and v.history
        and v.history[-1][2:4] == (j, 0)
        and v.board[j] == -13
        and v.quiet < 48
    ):
        return
    other = [m for m in v.actions if m[1] == j and 2 <= v.board[m[0]] <= 6]
    if not other:
        return
    rows = inputs(actor, v)
    a = torch.tensor([rows[old]] * len(other), dtype=torch.float32)
    b = torch.tensor([rows[m] for m in other], dtype=torch.float32)
    p, val = infer(nets, a, b)
    return {
        m: (float(val[k]), float(p[k, 2] + p[k, 1] / 2))
        for k, m in enumerate(other)
        if p[k, 2] >= 0.50 and val[k] >= 0.04
    }


def compare(actor, nets, v, old):
    pool = candidates(actor, nets, v, old)
    if not pool:
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return
    safe = choices(v, guard=g) - g.losses - g.hangs - g.waste
    if old not in safe:
        return
    held = d.check(sorted(safe.intersection(pool)), 3, True)
    if not held:
        return
    alt = max(sorted(held), key=pool.get)
    return Proposal(alt, *pool[alt], refutation(actor, v, old, alt))


def reserve(table, top, old, alt, share):
    """Both actions must survive all prior filters. Keep the strongest outsider."""
    if min(table.get(old, 0), table.get(alt, 0)) <= 0:
        return top
    if share is not None:
        mass = table[alt] + table[old]
        table[alt] = mass * min(0.95, max(0.05, share))
        table[old] = mass - table[alt]
    return [old, alt, *[a for a in top if a not in (old, alt)][:1]]


def retry(actor, v, old, proposal, share, prior):
    search = copy(actor.search)
    original = search.shortlist
    cuts = []

    def shortlist(view, ranked):
        top = original(view, ranked)
        if view is not v:
            return top
        alt = proposal.move
        pair = [ranked.get(m, 0) for m in (old, alt)]
        cuts.append((alt in top, *pair))
        return reserve(ranked, top, old, alt, share)

    search.shortlist = shortlist
    p = search.refine(actor, v, prior)
    # Isolate substitutions. Never move elsewhere solely because of pruning.
    chosen = v.actions[p.index(max(p))]
    return (chosen if chosen == proposal.move else old), cuts


def reconsider(actor, nets, v, old):
    proposal = compare(actor, nets, v, old)
    if not proposal:
        return
    prior = neural_prior(actor, v)
    results = {}
    for mode, share in zip(MODES[:3], (None, 0.5, proposal.share), strict=True):
        results[mode], cuts = retry(actor, v, old, proposal, share, prior)
    results["guarded"] = old if proposal.warning else results["learned"]
    return proposal, results, cuts


def decide(actor, nets, v, used):
    check(v)
    p = probabilities(actor, v)
    old = v.actions[p.index(max(p))]
    return old, None if used else reconsider(actor, nets, v, old)
