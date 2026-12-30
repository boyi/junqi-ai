"""Secondary 094 rule. Prefer an interchangeable defender away from the flag."""

from junqi.envs.game import reconstruct, rotate
from junqi.search.guard import entrances
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.siege import SiegePlayer, propose, prove


def retain(v, q):
    """At a new defence only, try the same destination with the same rank."""
    src, dst = q.move
    if not q.depth or src not in (home := entrances(v.board.index(12))):
        return q
    d = Defence(v)
    allowed = choices(v, guard=d.guard) - d.guard.hangs
    for a in sorted(allowed):
        i, j = a
        if i in home or j != dst or v.board[i] != v.board[src]:
            continue
        if d.check([a], 3, True) and prove(v, d, a, q.depth, True):
            return q._replace(move=a)
    return q


def decide(actor, v, remaining):
    old, q = propose(actor, v, remaining)
    return old, q if remaining else retain(v, q)


class SentryPlayer(SiegePlayer):
    def step(self, own, side, first, events, remaining=0):
        v = reconstruct(own, side, first, events)
        _, q = decide(self.actor, v, remaining)
        return rotate(q.move, side), q.remaining
