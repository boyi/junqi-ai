"""Cover a newly opened railway to a mine beside our exposed flag."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.envs.game import reconstruct, rotate
from junqi.search import branch_play as play
from junqi.search.guard import entrances

p = play.p


def targets(v):
    if not v.history:
        return False
    last = v.history[-1]
    return (
        last[0] == 1
        and last[3:5] == (2, 11)
        and last[2] in entrances(v.board.index(12))
        and any(e[5] >= 0 for e in v.history)
    )


def rails(board, known, target):
    """Engineer sources that could reach the mine, never a particular hidden army."""
    b = list(board)
    for k, rs in known.items():
        if 1 in rs and b[k] == -13:
            b[k] = -1
    return {a for a, t in moves(b, 1) if t == target and b[a] == -1}


def opened(v, known):
    before = list(v.board)
    _, start, target = v.history[-1][:3]
    # Occupancy alone suffices to test whether the attacker's departure
    # opened a route for some other token still present.
    before[start] = -2
    return rails(v.board, known, target) - rails(before, known, target)


def after(v, known, move):
    i, j = move
    b = list(v.board)
    b[j], b[i] = b[i], 0
    return rails(b, known, v.history[-1][2])


@dataclass(frozen=True)
class Cut:
    move: tuple[int, int]
    sources: tuple[int, ...]
    depth: int


@torch.no_grad()
def propose(actor, v, old):
    p.check(v)
    if old not in v.actions:
        raise ValueError("expected legal control")
    if not targets(v):
        return None
    d = p.Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes:
        return None
    newly = opened(v, g.known)
    # Even occupying the destination and removing the victim would leave
    # a route for a compatible attacker. Don't disturb an existing block.
    if not newly.intersection(after(v, g.known, old)):
        return None
    pool = [
        m
        for m in v.actions
        if m in g.allowed
        and not v.board[m[1]]
        and m not in g.hangs
        and not after(v, g.known, m)
    ]
    if not pool:
        return None
    prior = dict(zip(v.actions, p.neural_prior(actor, v), strict=True))
    for m in sorted(pool, key=prior.get, reverse=True):
        if depth := play.horizon(v, old, m):
            return Cut(m, tuple(sorted(newly)), depth)
    return None


class Player:
    def __init__(self, base):
        self.base, self.actor = base, base.actor

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        s = state or play.Pending()
        raw, post = self.base.step(own, seat, first, h, s.base)
        if s.considered or not h or h[-1][3] != 2:
            return raw, play.Pending(post, s.considered)
        v = reconstruct(own, seat, first, h)
        q = propose(self.actor, v, rotate(raw, seat))
        if q and s.base == post == play.State():
            raw = rotate(q.move, seat)
        return raw, play.Pending(post, q is not None)
