"""Use the last mobile piece for a possible flag win when every alternative loses."""

from junqi.envs.game import reconstruct, rotate
from junqi.search.endgame import mobile
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


def only_chance(v):
    """One reachable flag candidate, all other moves refuted within two replies.

    A possible win is enough here. Unknown outcomes on ANY other move
    (including a possible draw or incomplete search) cancel the override.
    """
    check(v)
    targets = [m for m in v.actions if m[1] in (1, 3) and v.board[m[1]] == -13]
    if not targets or len(v.actions) < 2 or mobile(v.board, 0) != 1:
        return None
    proof = Defence(v)
    hits = [m for m in targets if 12 in proof.guard.known[m[1]]]
    if len(hits) != 1:
        return None
    hit = hits[0]
    other = [m for m in v.actions if m != hit]
    if len(proof.check(other, 2, False)) == len(other):
        return hit
    return None


class LastChancePlayer:
    """Optional wrapper around a player with a per-seat used bit, such as 107."""

    def __init__(self, player):
        self.player = player

    def step(self, own, side, first, events, used=False):
        v = reconstruct(own, side, first, events)
        hit = only_chance(v)
        if hit is not None:
            return rotate(hit, side), used
        return self.player.step(own, side, first, events, used)
