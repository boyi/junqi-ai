"""Keep the senior officer on the front line, and use another unit elsewhere."""

import torch

from junqi.agents.inference import neural_prior
from junqi.search import front_cover, pursuit, riposte
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check


def alternatives(v, q, rows):
    check(v)
    return [
        (i, j)
        for i, j in v.actions
        if j != q.attack[1]
        and 2 <= v.board[i] <= 6
        and v.board[j] == -13
        and sum(p for rank, p in rows[j].items() if rank < v.board[i]) >= 0.5
    ]


class Player(front_cover.Player):
    @torch.no_grad()
    def change(self, v, q):
        check(v)
        ev = Evidence(v.history, stable_sampling=True)
        g = Guard(v, ev)
        rows = riposte.belief(self.base.actor.search, v, ev, g.known)
        options = alternatives(v, q, rows)
        safe = (
            pursuit.screen(v, q.attack, options, require_three=True)
            if options
            else set()
        )
        if not safe:
            return q.attack
        prior = dict(zip(v.actions, neural_prior(self.base.actor, v), strict=True))
        return min(safe, key=lambda a: (-prior[a], a))
