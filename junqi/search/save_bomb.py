"""Test a guaranteed capture in place of an elective bomb exchange."""

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, clean_capture, pursuit
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard


def kind(v, old, move):
    if move[1] == old[1]:
        return "same"
    if v.history and v.history[-1][2:4] == (move[1], 1):
        return "reply"
    return "elsewhere"


def propose(v, old, *, reply_only=False):
    """Do not defer an attack on a possible marshal, mine or flag."""
    i, j = old
    if v.board[i] != 10 or v.board[j] != -13:
        return None
    g = Guard(v, Evidence(v.history))
    if g.known[j] & {9, 11, 12}:
        return None
    offers = clean_capture.available(g)
    if not offers:
        return None
    safe = pursuit.screen(v, old, offers)

    def priority(move):
        a, b = move
        category = kind(v, old, move)
        return (
            category != "same",
            category != "reply",
            -min(g.known[b]),
            v.board[a],
            move,
        )

    move = min(safe, key=priority, default=None)
    # A veto on the broad proposal. Never choose a different untested fallback.
    if (
        move
        and reply_only
        and (
            kind(v, old, move) != "reply"
            or 8 in g.known[j]
            or min(g.known[move[1]]) <= min(g.known[j])
        )
    ):
        return None
    return move


class Player:
    """Keep the incoming and outgoing plan checks of the 184 policy."""

    def __init__(self, base, *, reply_only=False):
        self.reply_only = reply_only
        self.base = base
        self.actor = base.actor

    def step(self, own, seat, first, h, pending=None):
        m, post = self.base.step(own, seat, first, h, pending)
        empty = advance140.State()
        if pending in (None, empty) and post == empty:
            v = reconstruct(own, seat, first, h)
            new = propose(v, rotate(m, seat), reply_only=self.reply_only)
            if new:
                return rotate(new, seat), post
        return m, post
