"""Use a rival's joint action and rank forecast before risking a senior officer."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.envs.game import BASES, Action, reconstruct, rotate
from junqi.models import rival
from junqi.search import branch_play as play
from junqi.search.evidence import Evidence
from junqi.search.guard import after
from junqi.search.sampling import supported

ALARM = 0.40
MAX_AFTER = 0.08


def exposed(b):
    # Only a stronger officer or bomb counts. The special engineer turn
    # therefore cannot make an extra exposure.
    proxy = [-2 if x == -13 else x for x in b]
    return {(i, j) for i, j in moves(proxy, 1) if 7 <= b[j] <= 9}


def candidate(board, quiet, old):
    if board[old[1]] or quiet >= 65 or not any(7 <= r <= 9 for r in board):
        return False
    return bool(exposed(after(list(board), *old)))


def distribution(actor, model, v, m):
    play.p.check(v)
    if m not in v.actions or v.board[m[1]] or v.quiet >= 69:
        raise ValueError("need an ongoing quiet move")
    b = after(list(v.board), *m)
    h = v.history + ((0, *m, 0, b[m[1]], -1, -1),)
    acts, x = rival.encode(actor.search, b, h, v.quiet + 1)
    return b, acts, rival.predict(model, acts, x) if acts else torch.empty(0, 10)


def risks(actor, model, v, m):
    b, acts, p = distribution(actor, model, v, m)
    risk = {}
    for n, (_, j) in enumerate(acts):
        if 7 <= b[j] <= 9:
            risk[j] = risk.get(j, 0.0) + float(p[n, b[j] :].sum())
    return risk


@dataclass(frozen=True)
class Save:
    move: Action
    target: int
    before: float
    residual: float
    depth: int


def protected(v, known, move):
    i, j = move
    b = after(list(v.board), i, j)
    return all(
        not any(b[j] < r <= 10 for r in known[src]) for src, k in exposed(b) if k == j
    )


@torch.no_grad()
def propose(actor, model, v, old, *, alarm=ALARM):
    play.p.check(v)
    if old not in v.actions:
        raise ValueError("illegal incumbent")
    if not candidate(v.board, v.quiet, old):
        return None
    losses = risks(actor, model, v, old)
    if not losses or max(losses.values()) < alarm:
        return None
    target = max(losses, key=losses.get)
    source = old[0] if target == old[1] else target
    g = play.p.Defence(v).guard
    if g.forced or g.danger or g.probes:
        return None
    pool = [
        m
        for m in v.actions
        if m[0] == source
        and m != old
        and m[1] not in BASES
        and not v.board[m[1]]
        and m in g.allowed
        and m not in g.hangs
        and protected(v, g.known, m)
    ]
    if not pool:
        return None
    prior = dict(zip(v.actions, play.p.neural_prior(actor, v), strict=True))
    for m in sorted(pool, key=prior.get, reverse=True)[:3]:
        residual = sum(risks(actor, model, v, m).values())
        if residual <= MAX_AFTER and (depth := play.horizon(v, old, m)) >= 2:
            return Save(m, target, losses[target], residual, depth)
    return None


def threats(v, move):
    """All immediate losses to a larger officer or bomb after a quiet move."""
    play.p.check(v)
    if move not in v.actions or v.board[move[1]]:
        raise ValueError("expected quiet move")
    known = supported(Evidence(v.history))
    b = after(list(v.board), *move)
    return {(i, j, r) for i, j in exposed(b) for r in known[i] if b[j] < r <= 10}


class Player:
    def __init__(self, base, model, *, same=False, preserve=False):
        self.preserve = preserve
        self.base, self.actor = base, base.actor
        self.model, self.same = model, same

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        s = state or play.Pending()
        raw, post = self.base.step(own, seat, first, h, s.base)
        if s.considered:
            return raw, play.Pending(post, True)
        v = reconstruct(own, seat, first, h)
        old = rotate(raw, seat)
        q = propose(self.actor, self.model, v, old)
        if (
            q
            and s.base == post == play.State()
            and (not self.same or q.move[0] == old[0])
            and (not self.preserve or threats(v, q.move) <= threats(v, old))
        ):
            raw = rotate(q.move, seat)
        return raw, play.Pending(post, q is not None)
