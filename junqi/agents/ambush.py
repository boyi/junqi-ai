"""Experimental player. Keep one decision bit per seat and per game."""

from junqi._engine import moves
from junqi.envs.game import CAMPS, reconstruct, rotate
from junqi.models.ambush_net import load
from junqi.models.policy import load_actor
from junqi.search.ambush_guard import Warning, guarded
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


def exposes(v, move):
    """Does shelter let the offered piece trade up a rank as a bomb?"""
    check(v)
    i, d = move
    if move not in v.actions or d not in CAMPS or not v.history:
        raise ValueError("expected a camp move following an offer")
    j = v.history[-1][2]
    if (
        (i, j) not in v.actions
        or v.board[j] != -13
        or 10 not in Defence(v).guard.known[j]
    ):
        return
    b = after(list(v.board), i, d)
    b[j] = -10
    return next(((x, y) for x, y in moves(b, 1) if x == j and b[d] < b[y] <= 9), None)


def decide(actor, nets, v, used):
    move, spent, reason = guarded(actor, nets, v, used)
    if spent and not used and not reason and move[1] in CAMPS:
        reply = exposes(v, move)
        if reply:
            return (move[0], v.history[-1][2]), True, Warning("trade", 10, reply)
    return move, spent, reason


class AmbushPlayer:
    def __init__(self, base, weights):
        self.actor = load_actor(base)
        self.nets = load(weights)

    def step(self, own, side, first, events, used=False):
        v = reconstruct(own, side, first, events)
        move, spent, _ = decide(self.actor, self.nets, v, used)
        return rotate(move, side), spent
