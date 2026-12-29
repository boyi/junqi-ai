"""Estimate whether a route stays open, then price the reply to mine clearance."""

from dataclasses import dataclass
from math import fsum

from junqi._engine import moves
from junqi.models.reaction import probabilities
from junqi.search.evidence import Evidence, combat, turns
from junqi.search.guard import after
from junqi.search.sampling import supported


@dataclass(frozen=True)
class Outlook:
    floor: float
    ceiling: float
    projected: float
    counter: float
    stranded: float


def approaches(board, target):
    return [i for i, j in moves(board, 0) if j == target and board[i] == 1]


def outcomes(board, occupied, known, i, d):
    if not board[d]:
        return [after(board, i, d)]
    ranks = (1,) if turns(i, d, occupied) else known[i]
    result = []
    for outcome in sorted({combat(r, board[d]) for r in ranks if r <= 10}):
        if outcome == 4:
            return []
        b = board.copy()
        b[i] = 0
        if outcome != 2:
            b[d] = 0 if outcome == 3 else -13
        result.append(b)
    return result


def feasible(board, history, j):
    # Conditional branch only. Reserve one mine for the target, then recompute
    # the rank support before allowing a quiet reply by any other token.
    ev = Evidence(history, stable_sampling=True)
    t = ev.at[j]
    if 11 not in ev.options[t]:
        raise ValueError("target cannot be a mine")
    ev.options[t] = frozenset((11,))
    b = board.copy()
    for i, ranks in supported(ev).items():
        b[i] = -min(ranks)
    return set(moves(b, 1))


def reply_cost(net, board, history, i, j):
    """A hypothetical successful probe after a public quiet reply."""
    if board[i] != 1 or board[j] != -13:
        raise ValueError("expected an engineer against a concealed piece")
    cleared = after(board, i, j)
    post = history + ((0, i, j, 1, 1, -1, -1),)
    weights = probabilities(net, cleared, post, 0)
    counter = 0.0
    stranded = 0.0
    for (x, d), p in weights.items():
        if d != j:
            continue
        counter += p
        # Occupancy if the attacker survives. This is support geometry only,
        # not a claim that the supporting piece wins the exchange.
        if not any(k == j for _, k in moves(after(cleared, x, j), 0)):
            stranded += p
    return counter, stranded


def assess(net, v, known, stage, j):
    if v.board[stage[1]] or stage not in v.actions or v.board[j] != -13 or v.moved[j]:
        raise ValueError("expected an opening move toward an unmoved piece")
    b = after(list(v.board), *stage)
    if not approaches(b, j):
        raise ValueError("no resulting engineer route")
    history = v.history + ((0, *stage, 0, b[stage[1]], -1, -1),)
    weights = probabilities(net, b, history, v.quiet + 1)
    possible = feasible(b, history, j)
    occupied = {i for i, r in enumerate(b) if r}
    floors = []
    ceilings = []
    risk = []
    alone = []
    mass = []
    for (i, d), p in weights.items():
        if i == j:
            continue
        reach = [approaches(c, j) for c in outcomes(b, occupied, known, i, d)]
        if not any(reach):
            continue
        ceilings.append(p)
        if all(reach):
            floors.append(p)
        # No guessed combat results. Restrict second-reply forecasts to a
        # legal quiet first reply and an explicitly hypothetical mine.
        if b[d] or (i, d) not in possible:
            continue
        next_history = history + ((1, i, d, 0, 0, -1, -1),)
        counter, stranded = reply_cost(
            net, after(b, i, d), next_history, min(reach[0]), j
        )
        mass.append(p)
        risk.append(counter * p)
        alone.append(stranded * p)
    return Outlook(fsum(floors), fsum(ceilings), fsum(mass), fsum(risk), fsum(alone))
