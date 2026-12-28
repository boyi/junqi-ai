"""Preserve a mobile unit when the proposed enemy headquarters cannot hold the flag."""

from junqi.envs.game import BASES
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.rescue import Defence
from junqi.search.safety import choices


def candidates(v, first, proof):
    """Require a legal, tactically screened replacement from the original view."""
    guard = proof.guard
    j = first[1]
    if (
        j not in (1, 3)
        or v.board[j] == -12
        or 12 in guard.known.get(j, ())
        or guard.forced
        or guard.danger
        or v.quiet >= 68
    ):
        return set()
    wins, losses, _ = terminal_moves(v, guard)
    if first in wins or first in prove(v, guard.known)[1]:
        return set()
    safe = choices(v, guard=guard) - losses - guard.losses - guard.hangs - guard.waste
    pool = {
        (a, b)
        for a, b in safe
        if b not in BASES
        and not (7 <= v.board[a] <= 10 and b < 10 and v.board[b] == -13)
    }
    # Keep an existing defensive certificate at every tested depth. An
    # inconclusive proof about a replacement must not erase a commitment.
    for depth in (1, 2, 3):
        if not pool:
            break
        if proof.check([first], depth, True):
            pool = proof.check(sorted(pool), depth, True)
        else:
            pool -= proof.check(sorted(pool), depth, False)
    return pool


def reconsider(v, scores, prior):
    top = max(scores)
    first = v.actions[scores.index(top)]
    if first[1] not in (1, 3) or scores.count(top) != 1:
        return scores
    pool = candidates(v, first, Defence(v))
    if not pool:
        return scores
    # Prefer a move already searched. Ties, including unvisited moves when
    # the original result is one-hot, use the unmodified neural prior.
    k = max(
        (i for i, m in enumerate(v.actions) if m in pool),
        key=lambda i: (scores[i], prior[i]),
    )
    return [float(i == k) for i in range(len(scores))]
