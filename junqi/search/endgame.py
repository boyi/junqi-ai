"""Terminal tactics for the last mobile piece, from the moving player's view."""

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.search.evidence import combat, turns


def mobile(board, side):
    sign = 1 - 2 * side
    return sum(1 for i, rank in enumerate(board) if i not in BASES and 1 <= sign * rank <= 10)


def branch(v, guard, action, outcome, last):
    """Bound mobility after one possible fight, before the opponent replies."""
    i, j = action
    if outcome == 4:
        return "win"
    # Even the most mobile compatible enemy army has no reply. The referee
    # checks this before the quiet clock and before checking our own side.
    board = guard.possible.copy()
    board[i] = 0
    if outcome != 2:
        board[j] = 0 if outcome == 3 else v.board[i]
    replies = moves(board, 1)
    if not replies:
        return "win"
    if not outcome and v.quiet == 69:
        return "draw"
    if not last:
        return "live"

    certain = board.copy()
    for x, ranks in guard.known.items():
        if certain[x] < 0:
            certain[x] = -max(ranks)
    if outcome in (2, 3) or j in BASES:
        # If even the least mobile army can move, we will be blocked. If
        # it cannot, a trade might still win, so don't rule it out.
        return "loss" if moves(certain, 1) else "risk"
    status = "live"
    for x, takers in captures(board, j, guard, replies):
        if takers == guard.known[x]:
            return "loss"
        status = "risk"
    return status


def captures(board, j, guard, replies):
    occupied = {x for x, rank in enumerate(board) if rank}
    for x, y in replies:
        if y != j:
            continue
        ranks = guard.known[x]
        limit = 1 if turns(x, j, occupied) else 10
        takers = {r for r in ranks if r <= limit and combat(r, board[j]) != 2}
        if takers:
            yield x, takers


def exposure(v, guard, action, prediction):
    """Estimate a quiet move's risk without treating rank guesses as proof."""
    i, j = action
    if v.board[j] or j in BASES:
        return 1.0
    board = guard.possible.copy()
    board[i], board[j] = 0, board[i]
    risk = 0.0
    for x, takers in captures(board, j, guard, moves(board, 1)):
        row = prediction[x]
        mass = sum(row[r - 1] for r in guard.known[x])
        risk += sum(row[r - 1] for r in takers) / mass if mass else 1.0
    return min(1.0, risk)


def terminal_moves(v, guard):
    """Identify certain wins, certain losses and possible losses separately."""
    wins, losses, risks = set(), set(), set()
    last = mobile(v.board, 0) == 1
    if not last and mobile(guard.possible, 1) > 1:
        return wins, losses, risks
    for a in v.actions:
        i, j = a
        outcomes = {combat(v.board[i], r) for r in guard.known.get(j, ())} or {0}
        statuses = {branch(v, guard, a, c, last) for c in outcomes}
        if statuses == {"win"}:
            wins.add(a)
        elif statuses == {"loss"}:
            losses.add(a)
        elif statuses & {"risk", "loss"} and "win" not in statuses:
            risks.add(a)
    return wins, losses, risks


def endgame_prior(v, guard, prior, prediction, *, breaches=None):
    wins, losses, risks = terminal_moves(v, guard)
    if guard.wins:
        return prior
    if wins:
        keep = wins
    elif guard.danger or guard.forced:
        # At the deadline a quiet draw can beat a suicidal last defence.
        if v.quiet != 69 or not guard.danger or not guard.forced or not guard.forced <= losses:
            return prior
        keep = {a for a in v.actions if not v.board[a[1]]}
    elif losses or risks or breaches:
        keep = guard.allowed - losses
        if breaches:
            keep = keep - breaches or keep
    else:
        return prior
    if not keep:
        return prior
    # An earlier repetition mask can suppress the only surviving move.
    active = any(p and a in keep for a, p in zip(v.actions, prior))
    weights = []
    for a, p in zip(v.actions, prior):
        weight = (p if active else 1.0) if a in keep else 0.0
        if weight and a in risks:
            weight *= 0.04 ** exposure(v, guard, a, prediction)
        weights.append(weight)
    total = sum(weights)
    return [p / total for p in weights]
