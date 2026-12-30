"""Experimental endgame guard for 086. Kept separate from the frozen tournament actor."""

from junqi.envs.game import CAMPS
from junqi.search.endgame import mobile
from junqi.search.matched_plan import MatchedSearch
from junqi.search.rescue import Defence


def exposed(v, action):
    i, j = action
    return (
        48 <= v.quiet < 69
        and i in CAMPS
        and j not in CAMPS
        and v.board[j] == 0
        and mobile(v.board, 0) == 1
    )


def shelter(v, action):
    """Protect a lone mobile piece near the draw, without suppressing captures.

    Only intervene on a quiet exit if a single alternative is certified
    against every next opposing reply, and that alternative stays in camp.
    """
    if not exposed(v, action):
        return action
    proof = Defence(v)
    if proof.guard.wins:
        return action
    safe = proof.check(v.actions, 1, True)
    if len(safe) == 1:
        only = next(iter(safe))
        if only[1] in CAMPS:
            return only
    return action


class Shelter(MatchedSearch):
    """Wrap the existing search instead of editing its weights or the frozen policy."""

    def refine(self, actor, v, prior, *, allow_rescue=True):
        scores = super().refine(actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return scores
        old = v.actions[scores.index(max(scores))]
        action = shelter(v, old)
        if old == action:
            return scores
        return [float(m == action) for m in v.actions]
