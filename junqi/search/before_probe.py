"""Play a contact before a low-probability probe only if the probe can wait."""

from dataclasses import dataclass

from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, View, reconstruct, rotate
from junqi.models import headquarters as hq
from junqi.search import advance140
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import combat
from junqi.search.flag_window import survives
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import opening

CUTOFF = 0.10


def retained(v, ranks, probe, contact):
    """All immediate combat outcomes must keep the stationary attacker alive.

    Supersets of the remaining identities suffice. A combat resets the quiet
    clock. On any surviving reply the adjacent HQ is still a legal destination.
    """
    a, b = contact
    if (
        probe not in v.actions
        or probe[1] not in hq.HQ
        or a == probe[0]
        or b in BASES
        or b not in ranks
        or contact not in v.actions
    ):
        return False
    for result in {combat(v.board[a], r) for r in ranks[b]}:
        board = list(v.board)
        board[a] = 0
        known = dict(ranks)
        if result != 2:
            del known[b]
            board[b] = v.board[a] if result == 1 else 0
        if not survives(board, probe[0], known):
            return False
    return True


def alternatives(v, old):
    d = Defence(v)
    g = d.guard
    wins, losses, _ = terminal_moves(v, g)
    if g.forced or g.danger or wins or old not in g.probes or prove(v, g.known)[1]:
        return set()
    candidates = choices(v, guard=g) - losses - g.losses - g.hangs - g.waste
    safe = {a for a in candidates if retained(v, g.known, old, a)}
    for depth in (1, 2, 3):
        if not safe:
            break
        if d.check([old], depth, True):
            safe = d.check(sorted(safe), depth, True)
        else:
            safe -= d.check(sorted(safe), depth, False)
    return safe


def protect(v, contact):
    """A veto, not a second chance to select a different contact."""
    a, b = contact
    rank = v.board[a]
    targets = Defence(v).guard.known[b]
    outcomes = {combat(rank, r) for r in targets}
    return 1 in outcomes and (rank < 5 or outcomes == {1})


def propose(actor, model, v, old):
    a, j = old
    if (
        old not in v.actions
        or j not in hq.HQ
        or not 7 <= v.board[a] <= 9
        or any(v.board[k] != -13 for k in hq.HQ)
    ):
        return None
    # A failed test can leave both occupants face down. The public result
    # has still settled the flag location and we must not trigger again.
    if any(not e[0] and e[2] in hq.HQ for e in v.history):
        return None
    p = model.left(hq.inputs(actor.search, v))
    if (p if j == 1 else 1 - p) > CUTOFF:
        return None
    options = alternatives(v, old)
    if not options:
        return None
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    return min(options, key=lambda m: (-prior[m], m))


@dataclass(frozen=True)
class Pending:
    root: View
    contact: Action
    probe: Action

    def follow(self, v):
        n = len(self.root.history)
        if (
            len(v.history) != n + 2
            or v.history[:n] != self.root.history
            or v.history[n][:3] != (0, *self.contact)
            or opening(v) != opening(self.root)
            or self.probe not in v.actions
        ):
            raise ValueError("stale or broken flag plan")
        # A marshal's death can expose the other flag during either combat.
        if v.board[4 - self.probe[1]] != -12:
            return self.probe


class Player:
    def __init__(self, base, model, *, wide=False):
        self.wide = wide
        self.base = base
        self.actor = base.actor
        self.model = model

    def step(self, own, seat, first, h, pending=None):
        empty = advance140.State()
        if isinstance(pending, Pending):
            m = pending.follow(reconstruct(own, seat, first, h))
            if m:
                return rotate(m, seat), empty
            return self.base.step(own, seat, first, h, None)
        m, post = self.base.step(own, seat, first, h, pending)
        old = rotate(m, seat)
        if pending in (None, empty) and post == empty and old[1] in hq.HQ:
            v = reconstruct(own, seat, first, h)
            offer = propose(self.actor, self.model, v, old)
            if offer and (self.wide or protect(v, offer)):
                return rotate(offer, seat), Pending(v, offer, old)
        return m, post
