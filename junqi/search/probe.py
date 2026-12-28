"""Compare a senior's blind attack with a cheaper probe on the same line."""

from math import log

from junqi.envs.game import BASES
from junqi.search.clearance import opens_route
from junqi.search.guard import entrances
from junqi.search.safety import choices


def eligible(v, move):
    i, j = move
    return (
        7 <= v.board[i] <= 9
        and j < 10
        and j not in BASES
        and v.board[j] == -13
        and not v.moved[j]
        and v.quiet < 24
    )


def propose(v, move, guard, prior):
    """All candidates must pass the same tactical filter as the original."""
    i, j = move
    if guard.forced or guard.danger or not eligible(v, move):
        return None
    ranks = guard.known[j]
    if 11 not in ranks or len(ranks) < 2:
        return None
    direct = {m for m in v.actions if m[1] == j and 1 <= v.board[m[0]] <= 6}
    routes = {m for m in v.actions if m[0] == i and opens_route(v.board, m, j)}
    if not direct and not routes:
        return None
    allowed = choices(v, guard=guard)
    if move not in allowed:
        return None
    options = (direct & allowed) or (routes & allowed)
    return max(
        sorted(options),
        key=lambda m: (v.board[m[0]] == 1, prior[v.actions.index(m)]),
        default=None,
    )


def features(v, move, alt, pred, prior):
    i, j = move
    rank = v.board[i]
    other = v.board[alt[0]]
    row = pred[j]
    army = [r for k, r in enumerate(v.board) if k not in BASES and 1 <= r <= 10]
    return [
        1.0,
        (rank - 8),
        float(other == 1),
        float(2 <= other <= 6),
        float(j in (5, 7, 9)),
        float(-12 in v.board),
        float(-12 in v.board and j in entrances(v.board.index(-12))),
        army.count(1) / 3,
        sum(7 <= r <= 9 for r in army) / 4,
        len(army) / 21,
        len([k for k in v.board if k < 0]) / 25,
        row[10],
        row[9],
        sum(row[rank - 1 : 9]),
        sum(row[:5]),
        min(1.0, len(v.history) / 100),
        float(alt[1] == j and rank == 9),
        float(alt[1] == j and army.count(1) == 1),
        float(len([m for m in v.actions if m[0] == i and v.board[m[1]] < 0]) > 1),
        min(1.0, log(1 + 100 * prior[v.actions.index(alt)]) / 5),
        min(1.0, log(1 + 100 * prior[v.actions.index(move)]) / 5),
    ]


WIDTH = 21
MARGIN = 0.01
MINE_FEATURE = 11


def weights(data):
    from math import isfinite

    if len(data) != 2 or any(
        len(row) != WIDTH or not all(isfinite(x) and abs(x) <= 4 for x in row)
        for row in data
    ):
        raise ValueError("expected two finite probe regressors")
    return tuple(tuple(row) for row in data)


def value(model, x, *, balanced=False):
    # The twin experiment deliberately balances the two labels. Mix
    # this stress distribution equally with the network by default.
    # The control gives both conditional gains identical weight.
    plain, mine = [sum(w * f for w, f in zip(row, x, strict=True)) for row in model]
    q = 0.5 if balanced else 0.5 * x[MINE_FEATURE] + 0.25
    return (1 - q) * plain + q * mine


def reconsider(model, v, guard, pred, prior, result, *, balanced=False):
    from junqi.search.rescue import Defence

    move = v.actions[result.index(max(result))]
    alt = propose(v, move, guard, prior)
    if alt is None:
        return result
    x = features(v, move, alt, pred, prior)
    if value(model, x, balanced=balanced) <= MARGIN:
        return result
    if Defence(v, guard).check([alt], 3, False):
        return result
    return [float(m == alt) for m in v.actions]
