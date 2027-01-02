"""Prove a mixed flag capture or blockade against the last mobile defender."""

from junqi._engine import encircle_plan
from junqi.envs.game import BASES, reconstruct, rotate
from junqi.search import route_attack as route
from junqi.search.evidence import combat
from junqi.search.paired_reply import check

# Separate budgets keep a long failed search from hiding a shorter proof.
BUDGETS = ((2, 1800), (3, 6000), (4, 12000))


def eligible(board, moved):
    # A mine cannot have moved or started outside the back two rows.
    # With just one mobile, at most three mines, a flag and two other
    # locked pieces can remain. Coordinates must be canonical.
    return (
        sum(x < 0 for x in board) <= 7
        and sum(
            x < 0 and i not in BASES and (i >= 10 or moved[i])
            for i, x in enumerate(board)
        )
        <= 1
    )


def start(v, old, *, budgets=BUDGETS, usage=None):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposed move")
    if not eligible(v.board, v.moved):
        return
    ranks = route.masks(v)
    mobile = [
        i for i, bits in enumerate(ranks) if i not in BASES and bits & route.MOBILE
    ]
    if len(mobile) != 1 or ranks[old[1]] == 1 << 12:
        return
    # If the incumbent already removes the last mover for certain it wins.
    if old[1] == mobile[0] and all(
        combat(v.board[old[0]], r) != 2
        for r in range(1, 12)
        if ranks[old[1]] & (1 << r)
    ):
        return
    for depth, budget in budgets:
        tree, spent = encircle_plan(v.board, ranks, v.quiet, depth, old, budget)
        if usage is not None:
            usage.append((depth, spent))
        if tree:
            choices = {tuple(path): move for path, move in tree}
            if len(choices) != len(tree) or () not in choices:
                raise ValueError("invalid proof")
            return route.Proof(v, depth, choices)


class Player:
    """Keep the original policy and its pending state until a win is proven."""

    def __init__(self, base):
        self.base = base

    def step(self, own, seat, first, h, pending=None):
        if isinstance(pending, route.Proof):
            v = reconstruct(own, seat, first, h)
            return rotate(pending.move(v), seat), pending
        move, post = self.base.step(own, seat, first, h, pending)
        v = reconstruct(own, seat, first, h)
        proof = start(v, rotate(move, seat))
        if proof:
            return rotate(proof.move(v), seat), proof
        return move, post
