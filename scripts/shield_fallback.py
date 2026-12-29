"""Additional offline fallback if both policies recommend the same quiet move."""

from junqi.agents.inference import neural_prior
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.shield_retreat import prefer_retreat
from scripts.shield_escape import selector as parent


def certified(actor, v, proposal):
    """Offer the policy's highest-ranked quiet move with a public hold proof."""
    proof = Defence(v)
    g = proof.guard
    pool = choices(v, guard=g) - g.hangs - g.losses - g.waste
    options = [m for m in sorted(pool) if not v.board[m[1]] and m != proposal]
    if not options:
        return proposal
    allowed = proof.check(options, 2, True)
    if not allowed:
        return proposal
    scores = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    return min(allowed, key=lambda m: (-round(scores[m], 6), m))


def selector(actors):
    pick = parent(actors)

    def select(name, v):
        if name != "fallback":
            return pick(name, v)
        proposal = pick("escape", v)

        def candidate(u):
            if pick("prior", u) != proposal:
                return proposal
            return certified(actors["old"], u, proposal)

        return prefer_retreat(actors["old"].search, v, proposal, candidate)

    return select
