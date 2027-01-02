"""Once per intervention, renew expiring cover if the actual reply permits it."""

from dataclasses import replace

import torch

from junqi._engine import coverage_status
from junqi.envs.game import reconstruct, rotate
from junqi.search import blockade, mine_guard
from junqi.search.race207 import Player
from junqi.search.rail_escape import free
from junqi.search.rescue import Defence


@torch.no_grad()
def renew(actor, v, move, pending, post, *, sacrifice=False, budget=24000):
    if not (
        type(pending) is mine_guard.Pending
        and type(post) is mine_guard.Pending
        and pending.depth == 2
        and post.depth == 1
        and pending.token is None
        and post.token is None
        and free(pending.base)
        and free(post.base)
        and post.root == v
        and post.move == move
    ):
        return post
    pending.validate(v)
    d = Defence(v)
    verdict = coverage_status(v.board, d.masks, v.quiet, move, 3, budget)
    if verdict is True:
        return replace(post, depth=2)
    g = d.guard
    if (
        verdict is None
        or g.forced
        or g.danger
        or g.probes
        or v.board[move[1]]
        or blockade.analyze(v, move).can_win
    ):
        return post
    pool = [
        m
        for m in mine_guard.candidates(d)
        if m != move and mine_guard.holds(d, m, 3, budget)
    ]
    if not pool and sacrifice:
        # An obligation longer than two rounds may require offering a piece.
        # Never use a cut-off as evidence that every other defence failed.
        if any(
            coverage_status(v.board, d.masks, v.quiet, m, 3, budget) is not False
            for m in v.actions
            if m not in g.hangs
        ):
            return post
        pool = [
            m
            for m in v.actions
            if m in g.hangs and not v.board[m[1]] and mine_guard.holds(d, m, 3, budget)
        ]
    if not pool:
        return post
    chosen = mine_guard.choose(actor, v, pool)
    return replace(post, depth=2, move=chosen)


class Extended(Player):
    """Do not assume an additional round until after seeing the reply."""

    def __init__(self, base, models, *, sacrifice=False):
        super().__init__(base, models)
        self.sacrifice = sacrifice
        self.renewed = False

    def step(self, own, seat, first, h, pending=None):
        a, post = super().step(own, seat, first, h, pending)
        if self.change and len(h) == self.change[0] + 2:
            v = reconstruct(own, seat, first, h)
            extra = renew(
                self.base.actor,
                v,
                rotate(a, seat),
                pending,
                post,
                sacrifice=self.sacrifice,
            )
            self.renewed = extra is not post
            if self.renewed:
                return rotate(extra.move, seat), extra
        return a, post
