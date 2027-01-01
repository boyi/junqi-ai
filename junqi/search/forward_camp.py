"""Conditional opening defence when a bomb would expose a senior officer."""

import torch

from junqi.envs.game import CAMPS, reconstruct, rotate
from junqi.search import advance140, bomb_budget, pursuit, regroup
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check

LIMIT = 16


def alternative(search, v, m):
    check(v)
    i, j = m
    b = v.board
    if not (
        len(v.history) < LIMIT
        and m in v.actions
        and 30 <= i < 50
        and i % 5 in (0, 4)
        and 5 <= j < i
        and (i - j) % 5 == 0
        and b[i] == 10
        and b[j] == -13
        and b[i + 5] in (7, 8, 9)
    ):
        return
    x = next((k for k in range(j - 5, 4, -5) if b[k]), None)
    if x is None or b[x] != -13:
        return
    guard = Guard(v, Evidence(v.history))
    if not any(b[i + 5] <= r <= 10 for r in guard.known[x]):
        return
    ranks, p = bomb_budget.before(search, v, m)
    if 12 in ranks or p < 0.75:
        return
    routes = [
        a
        for a in regroup.options(v, m, guard)
        if a[0] == i + 5 and a[1] in CAMPS and a[1] // 5 <= i // 5
    ]
    if routes:
        return min(pursuit.screen(v, m, routes, require_three=True), default=None)


class Player:
    def __init__(self, base):
        self.base = base

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        m, post = self.base.step(own, seat, first, h, pending)
        if (
            len(h) < LIMIT
            and (pending is None or pending == advance140.State())
            and post == advance140.State()
        ):
            v = reconstruct(own, seat, first, h)
            a = alternative(self.base.actor.search, v, rotate(m, seat))
            if a:
                return rotate(a, seat), post
        return m, post
