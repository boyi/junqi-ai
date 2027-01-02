"""Spend a cheaper attacker, or choose a better target, once per game."""

from dataclasses import dataclass, field
from math import fsum

import torch

from junqi.envs.game import BASES, reconstruct, rotate
from junqi.models import strike
from junqi.search import advance140, pursuit, strike_elsewhere
from junqi.search.paired_reply import check


def shortlist(v, m, table):
    """No access to the opponent's ranks or candidate plans."""
    i, j = m
    if j not in table:
        return []
    p = table[j]
    choices = []
    for a, z in v.actions:
        r = v.board[a]
        if z == j and 1 <= r <= 6:
            if p[9] >= 0.75 and (2 <= r <= 5 or (r == 1 and v.board.count(1) >= 2)):
                # Preserve engineers in preference to platoon and company leaders.
                cost = 3.5 if r == 1 else r
                choices.append((0, cost, (a, z), "defuse"))
            elif r >= 2 and fsum(p[: r - 1]) >= 0.80:
                choices.append((1, r, (a, z), "capture"))
        if a == i and z != j and z in table and fsum(p[:6]) >= 0.75:
            important = fsum(table[z][6:9])
            if important >= 0.60:
                choices.append((2, -important, (a, z), "retarget"))
    return [(move, kind) for _, _, move, kind in sorted(choices)]


def propose(v, m, table):
    check(v)
    options = shortlist(v, m, table)
    if not options:
        return
    safe = pursuit.screen(v, m, [a for a, _ in options], require_three=True)
    return next(((a, kind) for a, kind in options if a in safe), None)


def eligible(v, m):
    check(v)
    i, j = m
    return (
        len(v.history) < strike.LIMIT
        and v.board[i] == 10
        and v.board[j] == -13
        and j not in BASES
        and m in v.actions
    )


def consider(v, m):
    i, j = m
    return eligible(v, m) and any(
        (z == j and v.board[a] <= 6)
        or (a == i and z != j and v.board[z] == -13 and z not in BASES)
        for a, z in v.actions
    )


def alternative(search, model, v, m, elsewhere=False):
    if elsewhere:
        if eligible(v, m) and strike_elsewhere.attacks(v, m):
            row = strike.targets(search, v, m)[m[1]]
            return strike_elsewhere.propose(search, v, m, fsum(model.predict(row)[:6]))
        return
    if consider(v, m):
        rows = strike.targets(search, v, m)
        return propose(v, m, {j: model.predict(row) for j, row in rows.items()})


@dataclass(frozen=True)
class State:
    base: advance140.State = field(default_factory=advance140.State)
    changed: bool = False
    declined: bool = False


class Player:
    def __init__(self, base, model, elsewhere=False, protect=False):
        if protect and not elsewhere:
            raise ValueError("protection requires an attack elsewhere")
        self.protect = protect
        self.elsewhere = elsewhere
        self.base, self.model = base, model

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        state = pending or State()
        move, post = self.base.step(own, seat, first, h, state.base)
        if (
            not state.changed
            and not state.declined
            and len(h) < strike.LIMIT
            and state.base == post == advance140.State()
        ):
            v = reconstruct(own, seat, first, h)
            choice = alternative(
                self.base.actor.search,
                self.model,
                v,
                rotate(move, seat),
                self.elsewhere,
            )
            if choice:
                if self.protect and strike_elsewhere.conceded(
                    v, rotate(move, seat), choice[0]
                ):
                    return move, State(post, declined=True)
                return rotate(choice[0], seat), State(post, True)
        return move, State(post, state.changed, state.declined)
