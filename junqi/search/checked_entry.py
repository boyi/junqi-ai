"""Compare the budgeted attack policy to one which abstains on a timeout."""

from junqi._engine import coverage_status
from junqi.envs.game import reconstruct, rotate
from junqi.search import officer_entry as policy


def verdict(v, q):
    """A negative result concerns the public search envelope, not a forced loss."""
    policy.follow.check(v)
    d = policy.defence.Defence(v)
    return coverage_status(v.board, d.masks, v.quiet, q.old, q.depth, 1_000_000)


class Checked(policy.Player):
    """Keep 140 when the old move merely exhausted the search budget."""

    def __init__(self, base, mode="cover"):
        super().__init__(base, mode)

    def step(self, own, seat, first, h, state=None):
        m, s = super().step(own, seat, first, h, state)
        if s.offer and not (state and state.offer) and s.offer.accepts(self.mode):
            # An offer can only arise when both old and new base states
            # are empty. Retiring it still prevents a second intervention.
            v = reconstruct(own, seat, first, h)
            if verdict(v, s.offer) is not False:
                return rotate(s.offer.old, seat), policy.Pending(s.base, s.offer)
        return m, s
