"""Reply from the defender’s private view. Distinguish an exchange from a free take."""

from junqi.envs.game import reconstruct, rotate
from junqi.models.battle202 import threats
from junqi.search import horizon, intercept
from junqi.search.advance140 import State
from junqi.search.evidence import Evidence, combat
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.root_choice import idle
from junqi.search.safety import choices
from junqi.search.sampling import supported


def alternatives(v):
    """Classify by what the responder could prove. Never look at actual ranks."""
    check(v)
    if not v.history or v.history[-1][0] != 1 or v.history[-1][3] != 1:
        raise ValueError("expected an enemy capture")
    target = v.history[-1][2]
    rows = supported(Evidence(v.history))
    result = {}
    for m in v.actions:
        i, j = m
        if j != target:
            continue
        outcomes = {combat(v.board[i], r) for r in rows[target]}
        if 2 in outcomes:
            result[m] = "uncertain"
        elif 3 in outcomes:
            result[m] = "remove"
        else:
            possible = {x: dict.fromkeys(opts, 1.0) for x, opts in rows.items()}
            result[m] = "exposed" if threats(v.board, i, j, possible) else "free"
    return result


ORDER = ("free", "exposed", "remove", "uncertain")


def select(v, old):
    table = alternatives(v)
    if old not in v.actions:
        raise ValueError("illegal response")
    if not table or old in table:
        return
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or g.probes:
        return
    legal = choices(v, guard=g)
    candidates = [m for m, t in table.items() if t != "uncertain" and m in legal]
    if old not in legal or not candidates:
        return
    safe = intercept.holds(d, candidates, 2)
    for m in sorted(safe, key=lambda a: (ORDER.index(table[a]), v.board[a[0]], a)):
        if horizon.permit(v, g, (old, m)):
            return m


class Player:
    """One unanswerable recapture in place of a quiet move. For one seat and game."""

    def __init__(self, base):
        self.base = base
        self.changed = False

    @staticmethod
    def propose(v, old):
        if not v.board[old[1]]:
            new = select(v, old)
            if new is not None and alternatives(v)[new] == "free":
                return new

    def step(self, own, seat, first, h, pending=None):
        m, state = self.base.step(own, seat, first, h, pending)
        if (
            self.changed
            or len(h) < 31
            or h[-1][3] != 1
            or not idle(pending)
            or not isinstance(state, State)
            or not idle(state)
        ):
            return m, state
        v = reconstruct(own, seat, first, h)
        old = rotate(m, seat)
        if not any(j == v.history[-1][2] for _, j in v.actions):
            return m, state
        new = self.propose(v, old)
        if new is None:
            return m, state
        self.changed = True
        return rotate(new, seat), state


class TakeOnce(Player):
    """Explore one guaranteed removal, including exchanges, on public evidence."""

    propose = staticmethod(select)
