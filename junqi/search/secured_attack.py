"""Take over a known-flag attack only with a complete contingent strategy."""

from junqi.envs.game import BASES, reconstruct, rotate
from junqi.search import route_attack as route
from junqi.search.advance140 import State
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check

BUDGETS = ((2, 4500), (3, 6000), (4, 10000))


def known(v):
    """Both published flags and flags deduced after missing the other HQ."""
    return -12 in v.board or any(
        not s and j in (1, 3) and result in (1, 2, 3)
        for s, _, j, result, *_ in v.history
    )


def start(v, old, *, budgets=BUDGETS, usage=None):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference")
    if (
        sum(x < 0 for x in v.board) > 12
        or not any(j < 15 for _, j in v.actions)
        or not known(v)
    ):
        return
    guard = Guard(v, Evidence(v.history))
    if (
        not any(guard.known.get(i) == {12} for i in (1, 3))
        or guard.wins
        or old in guard.mates
        or old in terminal_moves(v, guard)[0]
    ):
        return
    # The incumbent already covers the last possible mobile defender.
    ranks = [0] * 60
    for cell, possible in guard.known.items():
        ranks[cell] = sum(1 << r for r in possible)
    if (
        sum(
            bool(mask & route.MOBILE) and i not in BASES for i, mask in enumerate(ranks)
        )
        < 2
    ):
        return
    return route.search(v, old, tuple(ranks), budgets=budgets, usage=usage)


class Player:
    """Only the caller's pending state owns a tree. Weights may be shared."""

    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    def step(self, own, seat, first, events, pending=None):
        if isinstance(pending, route.Proof):
            view = reconstruct(own, seat, first, events)
            return rotate(pending.move(view), seat), pending
        action, post = self.base.step(own, seat, first, events, pending)
        if pending not in (None, State()) or post != State():
            return action, post
        v = reconstruct(own, seat, first, events)
        proof = start(v, rotate(action, seat))
        if proof is None:
            return action, post
        return rotate(proof.move(v), seat), proof
