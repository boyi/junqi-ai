"""Sufficient tests for a free capture from either information set separately."""

from junqi._engine import moves
from junqi.search.evidence import combat, turns
from junqi.search.guard import after


def conceded(g, m):
    """The same intruder wins and survives every friendly countercapture.

    g comes from the player about to play a quiet move. Every winning
    attacker here has rank 6..9, hence identical non-engineer movement.
    """
    return threats(after(g.possible, *m), g.known)


def threats(b, known):
    result = set()
    for i, j in moves(b, 1):
        if not 5 <= b[j] <= 8:
            continue
        ranks = known[i]
        if not all(r <= 9 and r > b[j] for r in ranks):
            continue
        reply = after(b, i, j)
        if not any(z == j and reply[x] >= min(ranks) for x, z in moves(reply, 0)):
            result.add((i, j))
    return result


def available(g):
    """Attacker's view after the reply. No true identity of a target is required."""
    result = set()
    for i, j in g.legal:
        rank = g.possible[i]
        if not (2 <= rank <= 9 and j in g.known):
            continue
        if not all(combat(rank, r) == 1 for r in g.known[j]):
            continue
        reply = after(g.possible, i, j)
        occupied = {k for k, r in enumerate(reply) if r}
        if not any(
            z == j
            and not turns(x, z, occupied)
            and any(rank <= r <= 10 for r in g.known[x])
            for x, z in moves(reply, 1)
        ):
            result.add((i, j))
    return result
