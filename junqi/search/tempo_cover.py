"""Decline a delay that could immediately sacrifice the other piece we develop."""

from junqi._engine import moves
from junqi.search import regroup
from junqi.search.evidence import Evidence, turns
from junqi.search.guard import Guard, after
from junqi.search.interpose import uncovered
from junqi.search.paired_reply import check


def hazards(v, move):
    """Possible replies, never claims about the actual identity on that square."""
    check(v)
    if not move:
        return set()
    i, j = move
    if move not in v.actions or v.board[j]:
        raise ValueError("expected a legal quiet move")
    rank = v.board[i]
    if rank not in (7, 8, 10):
        return set()
    g = Guard(v, Evidence(v.history))
    b = after(g.possible, *move)
    occupied = {k for k, r in enumerate(b) if r}
    result = set()
    for x, y in moves(b, 1):
        if y != j:
            continue
        identities = g.known[x]
        if turns(x, j, occupied):
            identities = identities & {1}
        if rank == 10:
            # A cheap piece could take the bomb off the board, even via a turn.
            if any(r <= 6 for r in identities):
                result.add(x)
        elif any(rank < r <= 9 and uncovered(b, x, j, r) for r in identities):
            result.add(x)
    return result


class Player(regroup.Player):
    """Keep the original attack on a risky first delay. Leave retries unchanged."""

    def __init__(self, base, model):
        super().__init__(base, model, "develop", True)

    def first(self, v, q):
        a = super().first(v, q)
        return None if hazards(v, a) else a
