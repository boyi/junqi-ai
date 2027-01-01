"""Preserve live attack options when reacting to a quiet threat."""

from junqi._engine import moves
from junqi.search import proven_rescue, pursuit, pursuit_trap
from junqi.search.clean_capture import conceded
from junqi.search.evidence import combat, turns
from junqi.search.guard import after
from junqi.search.paired_reply import check


def origin(j, m):
    """Compare the same piece even if the two choices moved different pieces."""
    return m[0] if j == m[1] else j


def contacts(g, m):
    """Attacks in enemy territory that could win outright if the board stood still.

    This is a set of options. Different ranks need not be jointly possible, and
    the opponent moves before we can take any of them.
    """
    b = after(g.possible, *m)
    return {
        (origin(i, m), j)
        for i, j in moves(b, 0)
        if j < 30 and b[j] < 0 and any(combat(b[i], r) in (1, 4) for r in g.known[j])
    }


def counters(g, m):
    """Enemy attacks that could at least trade against a friendly officer."""
    b = after(g.possible, *m)
    occupied = {i for i, r in enumerate(b) if r}
    return {
        (i, origin(j, m))
        for i, j in moves(b, 1)
        if 5 <= b[j] <= 9
        and not turns(i, j, occupied)
        and any(b[j] <= r <= 10 for r in g.known[i])
    }


def at_stake(g, m):
    """Highest rank the opponent can take cleanly under every compatible identity."""
    b = after(g.possible, *m)
    return max((b[j] for _, j in conceded(g, m)), default=0)


def expensive(g, old, new, lost):
    if not lost:
        return False
    risk = at_stake(g, old)
    if not risk:
        # Merely anticipating a future chase. Don't abandon a live attack for it.
        return True
    exposed = {j for _, j in counters(g, new) - counters(g, old)}
    return any(i in exposed and g.possible[i] > risk for i, _ in lost)


def select(v, g, old, ranked, *, redirect=True):
    check(v)
    top = ranked[0]
    attack = contacts(g, old)
    if not attack or not expensive(g, old, top, attack - contacts(g, top)):
        return top
    # Retain all original contacts on a different screened rescue if possible.
    # Even the old move must not weaken the flag and blockade checks of the new one.
    options = [a for a in ranked[1:] if attack <= contacts(g, a)] if redirect else []
    choices = options + [old]
    allowed = pursuit.screen(v, top, choices)
    for a in choices:
        if a in allowed:
            return None if a == old else a
    return top


class Player(proven_rescue.Player):
    choose = staticmethod(select)

    def change(self, view, move):
        return proven_rescue.alternative(
            self.actor, view, move, robust=True, select=self.choose
        ) or pursuit_trap.prevent(self.actor, view, move, select=self.choose)


class Veto(Player):
    @staticmethod
    def choose(v, g, old, ranked):
        return select(v, g, old, ranked, redirect=False)
