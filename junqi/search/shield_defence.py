"""Optional 077D endgame check, separate from the frozen 077 experiment."""

from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.endgame import terminal_moves
from junqi.search.rescue import Defence
from junqi.search.shield import targets


def reconsider(v, proposal, baseline):
    """Use a certified two-reply defence in place of a speculative rear attack.

    The callback selects 061's move from this same observation. A failed hold
    proof is inconclusive. Only change course if the fallback has a positive
    certificate and does not walk into a proven loss on the following turn.
    """
    if proposal not in v.actions:
        raise ValueError("illegal proposal")
    _, target = proposal
    if target >= 10 or len({i for i, _ in v.actions}) > 3 or target not in targets(v):
        return proposal
    defence = Defence(v)
    guard = defence.guard
    options = guard.known[target]
    if 11 not in options or len(options) == 1 or defence.check([proposal], 2, True):
        return proposal
    if (
        guard.wins
        or terminal_moves(v, guard)[0]
        or prove(v, guard.known)[1]
        or analyze(v, proposal).can_win
    ):
        return proposal
    safe = baseline(v)
    if safe not in v.actions:
        raise ValueError("illegal fallback")
    if safe == proposal or not defence.check([safe], 2, True):
        return proposal
    if defence.check([safe], 3, False):
        return proposal
    return safe
