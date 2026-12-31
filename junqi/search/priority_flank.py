"""Can an officer our original attack removes survive the probe and raid a neighbour?"""

from math import inf

from junqi._engine import moves
from junqi.models.ambush import inputs
from junqi.search.ambush_guard import Warning
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def raids(v, old, alt):
    check(v)
    i, j = old
    x, y = alt
    if (
        j != y
        or v.board[j] != -13
        or not v.moved[j]
        or old not in v.actions
        or alt not in v.actions
        or not 2 <= v.board[x] <= 6 < v.board[i] <= 9
    ):
        raise ValueError("expected competing attacks on a moved unknown")
    # Only the intruder moves. Other enemy ranks affect neither its paths nor
    # ours. A failed probe leaves the intruder in place and vacates x.
    b = [-2 if r == -13 else r for r in v.board]
    b[x] = 0
    ranks = supported(Evidence(v.history, stable_sampling=True))[j]
    out = []
    for rank in sorted(ranks, reverse=True):
        if not v.board[x] < rank <= v.board[i]:
            continue
        b[j] = -rank
        for a, d in sorted(moves(b, 1)):
            if a != j or not b[d] or d == i or combat(rank, b[d]) not in (1, 4):
                continue
            # A tie still loses the bystander. A clean recapture is different.
            board = after(b, j, d)
            if b[d] == 12 or not any(
                q == d and combat(board[p], rank) == 1 for p, q in moves(board, 0)
            ):
                out.append(Warning("flank", rank, (a, d)))
    return out


def screen(v, old, selected):
    if selected == old:
        check(v)
        return old, None
    threats = raids(v, old, selected)
    return (old, threats[0]) if threats else (selected, None)


def price(v, threats, belief, material):
    """The intruder gets at most one reply. Charge its best capture per rank."""
    costs = {}
    for warning in threats:
        r = warning.rank
        victim = v.board[warning.reply[1]]
        if victim == 12:
            return inf
        costs[r] = max(costs.get(r, 0), material[victim])
    return sum(belief[r - 1] * c for r, c in costs.items())


def adjusted(actor, v, old, proposal, selected):
    check(v)
    if selected == old:
        return old, 0.0
    if selected != proposal.move:
        raise ValueError("unexpected substitute")
    risk = price(
        v, raids(v, old, selected), inputs(actor, v)[old], actor.search.material
    )
    return (old if risk >= proposal.value else selected), risk
