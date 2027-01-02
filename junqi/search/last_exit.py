"""Do not offer the last mobile piece when a rail-aware two-turn defence exists."""

from junqi._engine import moves
from junqi.envs.game import BASES, reconstruct, rotate
from junqi.search import blockade, intercept, mine_guard, rail_escape
from junqi.search.advance140 import State
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import combat
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices


def options(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal old move")
    # Keep captures and attacks. A quiet move can also win by trapping the
    # opponent; check that separately before overriding the baseline.
    if v.board[old[1]] or len(v.actions) < 2 or any(i != old[0] for i, _ in v.actions):
        return set()
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes or intercept.holds(d, [old], 1):
        return set()
    outlook = blockade.analyze(v, old)
    if outlook.can_win or not outlook.can_lose or prove(v, g.known)[1]:
        return set()
    wins, losses, _ = terminal_moves(v, g)
    if wins:
        return set()
    pool = choices(v, guard=g) - losses - g.losses - g.hangs - g.waste
    pool = sorted(m for m in pool if m != old and m[1] not in BASES)
    safe = intercept.holds(d, pool, 2)
    # A single extra tempo is insufficient. Also reject a replacement
    # already known to lose on the third reply.
    safe -= d.check(sorted(safe), 3, False)
    return safe


def local(v, old):
    safe = options(v, old)
    if not safe or old[1] < 30:
        return set()
    d = Defence(v)
    if d.check(sorted(safe), 1, True):
        return set()
    # Require a non-bomb attacker that can actually trade or capture on
    # this destination. Test its own geometry, with all blockers in place.
    i, j = old
    b = after(list(v.board), i, j)
    for x, ranks in d.guard.known.items():
        for rank in ranks:
            if not 1 <= rank <= 9 or combat(rank, v.board[i]) not in (1, 3):
                continue
            board = b.copy()
            board[x] = -rank
            if (x, j) in moves(board, 1):
                return safe
    return set()


class Cover(mine_guard.Pending):
    """The existing interception follow-up honors the last reply in both seats."""


class Player:
    alternatives = staticmethod(options)

    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    def step(self, own, seat, first, h, pending=None):
        a, post = self.base.step(own, seat, first, h, pending)
        if (
            not rail_escape.free(pending)
            or not isinstance(post, State)
            or not rail_escape.free(post)
        ):
            return a, post
        v = reconstruct(own, seat, first, h)
        safe = self.alternatives(v, rotate(a, seat))
        if not safe:
            return a, post
        move = mine_guard.choose(self.actor, v, sorted(safe))
        return rotate(move, seat), Cover(post, v, move, 1)
