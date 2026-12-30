"""A separate, retrospective test of keeping the last mover in a proven camp cycle."""

from junqi.search.matched_plan import MatchedSearch
from scripts.matched_shelter import exposed, shelter


def cycle(v, action):
    if not exposed(v, action) or len(v.history) < 4:
        return action
    last = v.history[-2][1:3]
    back = v.history[-4][1:3]
    if last[1] != action[0] or back != last[::-1]:
        return action
    return back if shelter(v, action) == back else action


class Cycle(MatchedSearch):
    def refine(self, actor, v, prior, *, allow_rescue=True):
        scores = super().refine(actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return scores
        old = v.actions[scores.index(max(scores))]
        action = cycle(v, old)
        if action == old:
            return scores
        return [float(m == action) for m in v.actions]
