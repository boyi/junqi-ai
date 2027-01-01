"""A matched comparison of a senior rescue with the incumbent's quiet move."""

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search import rival_save as guard

FLOOR = 0.20


def offer(actor, rival, v, old):
    q = guard.propose(actor, rival, v, old, alarm=FLOOR)
    if q and guard.threats(v, q.move) <= guard.threats(v, old):
        return q
    return None


class Player:
    """Accept or decline the first eligible rescue. Restore 140 for all later decisions."""

    def __init__(self, base, rival, accept):
        self.base, self.actor = base, base.actor
        self.rival, self.accept = rival, accept

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        s = state or guard.play.Pending()
        raw, post = self.base.step(own, seat, first, h, s.base)
        if s.considered:
            return raw, guard.play.Pending(post, True)
        v = reconstruct(own, seat, first, h)
        old = rotate(raw, seat)
        q = offer(self.actor, self.rival, v, old)
        if (
            q
            and s.base == post == guard.play.State()
            and self.accept(self.actor, self.rival, v, old, q)
        ):
            raw = rotate(q.move, seat)
        return raw, guard.play.Pending(post, q is not None)


def uncovered(x):
    # x[12] counts larger officers and bombs. The last column counts
    # surviving captors we can immediately remove for all compatible ranks.
    return x[..., 12] - x[..., -1] >= guard.ALARM


def keep_counter(actor, rival, v, old, q):
    from junqi.models.relief import encode

    x, _ = encode(actor, rival, v, old, q)
    return bool(uncovered(torch.tensor(x)))
