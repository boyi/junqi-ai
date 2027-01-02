"""Can an officer win another contact before spending this bomb?"""

from math import fsum

import torch

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.search import pursuit
from junqi.search.evidence import Evidence, combat, turns
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check
from junqi.search.riposte import belief
from junqi.search.sampling import supported


def attacks(v, m):
    check(v)
    return [
        (x, y)
        for x, y in v.actions
        if y != m[1] and y not in BASES and v.board[y] == -13 and 2 <= v.board[x] <= 9
    ]


def exposure(guard, rows, a):
    # Conditional geometry after a successful attack. The probabilities below are
    # marginal estimates before the fight; this is a heuristic, not a proof.
    b = after(guard.possible, *a)
    target = a[1]
    rank = b[target]
    occupied = {i for i, r in enumerate(b) if r}
    return fsum(
        prob
        for i, j in moves(b, 1)
        if j == target and not turns(i, j, occupied)
        for t, prob in rows[i].items()
        if rank <= t <= 10
    )


@torch.no_grad()
def assess(search, v, m):
    actions = attacks(v, m)
    if not actions:
        return []
    ev = Evidence(v.history, stable_sampling=True)
    guard = Guard(v, ev)
    if guard.forced or guard.danger or guard.probes:
        return []
    # The calibration model was trained on bomb targets only. Use the ordinary
    # rank estimate for this second officer's contact and prospective replies.
    rows = belief(search, v, ev, guard.known)
    result = []
    for x, y in actions:
        if (x, y) not in guard.allowed:
            continue
        p = fsum(prob for r, prob in rows[y].items() if r < v.board[x])
        risk = exposure(guard, rows, (x, y))
        result.append((p - risk, p, risk, x, y))
    return sorted(result, reverse=True)


def propose(search, v, m, small):
    if small < 0.75:
        return
    ranked = [(x, y) for score, _, _, x, y in assess(search, v, m) if score >= 0.65]
    if ranked:
        safe = pursuit.screen(v, m, ranked, require_three=True)
        return next(((a, "elsewhere") for a in ranked if a in safe), None)


def conceded(v, m, a):
    """After winning the alternative fight, can the bypassed unit eat the
    same friendly piece with every public identity? No claim about recaptures.
    """
    check(v)
    if (
        a not in attacks(v, m)
        or m not in v.actions
        or v.board[m[1]] != -13
        or v.board[m[0]] != 10
    ):
        raise ValueError("expected attacks on two different hidden targets")
    j = m[1]
    ranks = supported(Evidence(v.history))[j]
    board = after(list(v.board), *a)
    common = None
    for rank in sorted(ranks):
        if rank > 10:
            return set()
        board[j] = -rank
        wins = {
            y
            for x, y in moves(board, 1)
            if x == j and board[y] > 0 and combat(rank, board[y]) in (1, 4)
        }
        common = wins if common is None else common & wins
        if not common:
            return set()
    return common
