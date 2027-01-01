"""First sixteen plies only. Reconsider spending both bombs on probable small ranks."""

from math import fsum

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, regroup, riposte, tempo_cover
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import supported

LIMIT = 16
MINIMUM = 0.75


def previous(v):
    return next(
        (
            k
            for k, (s, _, _, c, r, *_) in enumerate(v.history)
            if not s and r == 10 and c == 3
        ),
        None,
    )


@torch.no_grad()
def before(search, v, m):
    check(v)
    i, j = m
    if m not in v.actions or v.board[i] != 10 or v.board[j] != -13:
        raise ValueError("expected an attack with a bomb on a dark piece")
    ev = Evidence(v.history, stable_sampling=True)
    ranks = supported(ev)
    p = riposte.belief(search, v, ev, ranks)[j]
    return sorted(ranks[j]), fsum(w for r, w in p.items() if r <= 6)


def alternative(base, own, seat, first, h, m):
    if len(h) >= LIMIT:
        return
    v = reconstruct(own, seat, first, h)
    if v.board[m[0]] != 10 or v.board[m[1]] != -13 or v.board.count(10) != 1:
        return
    k = previous(v)
    if k is None:
        return
    earlier = reconstruct(own, seat, first, h[:k])
    attack = v.history[k][1:3]
    for view, move in ((earlier, attack), (v, m)):
        ranks, risk = before(base.actor.search, view, move)
        if risk < MINIMUM or (view is v and 12 in ranks):
            return
    new = regroup.develop(base, v, m)
    if new and not tempo_cover.hazards(v, new):
        return new


class Player:
    def __init__(self, base):
        self.base = base

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        m, post = self.base.step(own, seat, first, h, pending)
        if (
            (pending is None or pending == advance140.State())
            and post == advance140.State()
            and 2 <= len(h) < LIMIT
        ):
            a = alternative(self.base, own, seat, first, h, rotate(m, seat))
            if a:
                return rotate(a, seat), post
        return m, post
