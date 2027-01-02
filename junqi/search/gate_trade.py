"""Count distinct engineer paths opened by an elective exchange near our flag."""

from dataclasses import dataclass, replace

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, reconstruct, rotate
from junqi.search import intercept
from junqi.search.advance140 import Promise, State
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import combat
from junqi.search.paired_reply import check
from junqi.search.rail_escape import free
from junqi.search.rescue import Defence
from junqi.search.safety import choices


@dataclass(frozen=True)
class Offer:
    move: Action
    before: tuple
    opened: tuple
    remaining: tuple
    fixed: tuple


def routes(board, gate):
    """Test every masked cell as an engineer, retaining all occupied blockers."""
    b = [-1 if x == -13 else x for x in board]
    return {x for x, j in moves(b, 1) if j == gate}


def opening(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    i, j = old
    b = v.board
    gate = b.index(12) - 5
    if b[j] != -13 or b[gate] != 11 or len(v.actions) < 2:
        return
    after = list(b)
    after[i] = after[j] = 0
    before = routes(b, gate)
    added = routes(after, gate) - before
    if not added:
        return
    d = Defence(v)
    g = d.guard
    if not all(combat(b[i], r) == 3 for r in g.known[j]):
        return
    engineers = {x for x, rs in g.known.items() if 1 in rs}
    if added & engineers:
        return d, before & engineers, added & engineers, engineers


def alternatives(v, old):
    result = opening(v, old)
    if not result:
        return
    d, before, added, engineers = result
    g = d.guard
    if g.forced or g.danger or g.probes or v.quiet >= 66:
        return
    if terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return
    pool = choices(v, guard=g) & (g.allowed - g.hangs)
    gate = v.board.index(12) - 5
    offers = {}
    for i, j in sorted(pool):
        if v.board[j]:
            continue
        b = list(v.board)
        b[i], b[j] = 0, b[i]
        left = routes(b, gate) & engineers
        if left <= before:
            offers[i, j] = tuple(sorted(left))
    safe = intercept.holds(d, offers, 2)
    if not safe:
        return
    fixed = tuple(sorted(x for x in added if g.known[x] == {1}))
    return [
        Offer(m, tuple(sorted(before)), tuple(sorted(added)), offers[m], fixed)
        for m in sorted(safe)
    ]


def propose(actor, v, old):
    pool = alternatives(v, old)
    if pool:
        prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
        return min(pool, key=lambda x: (len(x.remaining), -prior[x.move]))


class Player:
    """One opportunity per game. Create a fresh instance for each player and seat."""

    def __init__(self, base, accept=None, selector=propose):
        self.base = base
        self.actor = base.actor
        self.accept = accept
        self.selector = selector
        self.trial = None

    def step(self, own, seat, first, h, pending=None):
        a, post = self.base.step(own, seat, first, h, pending)
        if (
            self.trial is not None
            or not free(pending)
            or not isinstance(post, State)
            or not free(post)
        ):
            return a, post
        v = reconstruct(own, seat, first, h)
        old = rotate(a, seat)
        offer = self.selector(self.actor, v, old)
        if offer is None:
            return a, post
        take = self.accept is None or self.accept(self.actor, v, old, offer)
        self.trial = (v, old, offer, pending, post, take)
        if not take:
            return a, post
        return rotate(offer.move, seat), replace(post, promise=Promise(v, offer.move))


def preserve_attack(_actor, v, old, _offer):
    """Retain the 185 attack priority as a veto on the single intervention."""
    check(v)
    return not Defence(v).guard.known[old[1]].intersection({9, 11, 12})


def confirmed(v, old):
    """A new route for a known engineer, without sacrificing the attack priority."""
    result = opening(v, old)
    if not result:
        return False
    d, _, added, _ = result
    return any(d.guard.known[x] == {1} for x in added) and preserve_attack(
        None, v, old, None
    )
