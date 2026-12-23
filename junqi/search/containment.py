"""Contain an isolated mobile piece from the acting player's observation."""

from collections import Counter

from junqi._engine import moves, raids
from junqi.envs.game import BASES, CAMPS
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import ORIGINS
from junqi.search.guard import after
from junqi.search.joint import LAYOUTS, feasible


def mobility_bounds(evidence):
    """Range of surviving enemy pieces outside HQ with a mobile rank.

    Count identities, not cells that could move independently. Every layout
    must admit a complete rank matching, including all captured tokens.
    """
    opts = evidence.options
    candidates = tuple(
        k for k, (flag, *mines) in enumerate(LAYOUTS)
        if 12 in opts[flag] and all(11 in opts[m] for m in mines)
    )
    ids = feasible(tuple(frozenset(opts[t]) for t in ORIGINS), candidates)
    if not ids:
        raise ValueError("no compatible flag and mine layout")
    live = {t for cell, t in evidence.at.items() if cell not in BASES}
    counts = [len(live.difference(LAYOUTS[k])) for k in ids]
    return min(counts), max(counts)


def can_reply(v, guard, move):
    """Preserve even a possible blockade win, which outranks the quiet draw."""
    certain = list(v.board)
    for x, ranks in guard.known.items():
        certain[x] = -max(ranks)
    i, j = move
    certain[i], certain[j] = 0, certain[i]
    return bool(moves(certain, 1))


def space(board, x, odds):
    """Estimate the target's escapes and nearby refuges against static defenders."""
    b = board.copy()
    b[x] = 0
    strength = [max(0, r) for r in b]
    for i, j in moves(b, 0):
        if j not in CAMPS:
            strength[j] = max(strength[j], b[i])
    # Treat an occupied square conservatively, ignoring recaptures. Generate
    # the two movement patterns separately because only engineers can turn.
    reachable = {}
    for rank in (1, 2):
        b[x] = -rank
        reachable[rank] = {j for i, j in moves(b, 1) if i == x}
    cost = 0.0
    for j, r in enumerate(b):
        if r < 0 or j in BASES or (r and j in CAMPS):
            continue
        distance = abs(x // 5 - j // 5) + abs(x % 5 - j % 5)
        cover = strength[j]
        if cover == 11:
            escape = odds.get(1, 0)
        elif cover:
            escape = sum(p for rank, p in odds.items() if cover < rank < 10)
        else:
            escape = 1.0
        if not escape:
            continue
        cost += escape * (3 if j in CAMPS else 1) / (1 + distance)
        if j in reachable[2]:
            cost += escape * (2 if r else 1)
        elif j in reachable[1] and cover in (0, 11):
            cost += odds.get(1, 0)
    return cost


def screened(v, guard, x, actions):
    """Check the chase even if our apparent counterattack cannot break through.

    The fast enemy board makes defenders near the enemy flag unusually weak.
    A second envelope gives those pieces their strongest supported non-flag
    ranks. Only a proved flag may count as a way to win the race.
    """
    ranks = guard.known[x]
    attackers = sorted({min(ranks), max(ranks - {10} or ranks)})
    fortified = list(v.board)
    for cell, possible in guard.known.items():
        fortified[cell] = -max(possible - {12} or possible)
    for board in (guard.possible.copy(), fortified):
        for rank in attackers:
            board[x] = -rank
            danger = raids(board, v.quiet, actions)
            actions = [a for a, unsafe in zip(actions, danger, strict=True) if not unsafe]
            if not actions:
                return []
    return actions


def reconsider(v, prior, evidence, guard, cells, risks):
    """Reduce escape space during stalemates, without changing forcing lines."""
    original = v.actions[prior.index(max(prior))]
    if v.board[original[1]] or guard.forced or guard.danger:
        return prior
    tracked = [x for x, t in evidence.at.items() if x not in BASES and evidence.steps[t]]
    if len(tracked) != 1:
        return prior
    upper = mobility_bounds(evidence)[1]
    if upper > 2 or mobile(v.board, 0) <= upper or not can_reply(v, guard, original):
        return prior
    if terminal_moves(v, guard)[0]:
        return prior
    x = tracked[0]
    ranks = guard.known[x]
    mass = sum(cells[x][r - 1] for r in ranks)
    uniform = 1 / len(ranks)
    odds = {
        r: 0.8 * (cells[x][r - 1] / mass if mass else uniform) + 0.2 * uniform
        for r in ranks
    }
    actions = sorted(
        (i, j) for i, j in guard.allowed
        if not v.board[j] and j not in BASES and not risks.get((i, j))
    )
    # These stress tests need not correspond to a complete legal formation.
    actions = screened(v, guard, x, actions)
    if not actions:
        return prior
    weights = dict(zip(v.actions, prior, strict=True))
    recent = Counter((i, j) for away, i, j, *_ in v.history[-16:] if not away)
    costs = {a: space(after(guard.possible, *a), x, odds) + recent[a] for a in actions}
    best = min(actions, key=lambda a: (round(costs[a], 6), -weights[a]))
    if original in costs and costs[original] <= costs[best] + 0.1:
        return prior
    return [float(a == best) for a in v.actions]
