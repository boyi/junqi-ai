"""Consider moving the rear officer before clearing an edge railway with the last bomb."""

import torch

from junqi.envs.game import CAMPS, reconstruct, rotate
from junqi.search import advance140, pursuit, regroup
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check

LIMIT = 16


def alternative(v, m):
    check(v)
    i, j = m
    if not (
        2 <= len(v.history) < LIMIT
        and m in v.actions
        and 30 <= i < 50
        and i % 5 in (0, 4)
        and j == i - 5
        and v.board[i] == 10
        and v.board.count(10) == 1
        and v.board[j] == -13
        and v.history[-1][0] == 1
        and v.history[-1][2:4] == (j, 0)
    ):
        return
    rear = i + 5
    rank = v.board[rear]
    if not 7 <= rank <= 9:
        return
    # Only the first piece beyond the exchange can strike down this file.
    x = next((x for x in range(j - 5, 4, -5) if v.board[x]), None)
    if x is None or v.board[x] != -13:
        return
    g = Guard(v, Evidence(v.history))
    if 12 in g.known[j] or not any(rank <= r <= 10 for r in g.known[x]):
        return
    routes = [(a, b) for a, b in regroup.options(v, m, g) if a == rear and b in CAMPS]
    if routes:
        return min(
            pursuit.screen(v, m, sorted(routes), require_three=True), default=None
        )


class Player:
    def __init__(self, base):
        self.base = base

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        m, post = self.base.step(own, seat, first, h, pending)
        if (
            2 <= len(h) < LIMIT
            and (pending is None or pending == advance140.State())
            and post == advance140.State()
        ):
            v = reconstruct(own, seat, first, h)
            a = alternative(v, rotate(m, seat))
            if a:
                return rotate(a, seat), post
        return m, post
