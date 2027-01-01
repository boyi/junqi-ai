"""Move a bomb into camp to meet a strong officer before its second capture."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.envs.game import CAMPS, Action, reconstruct, rotate
from junqi.search import branch_play as play
from junqi.search.evidence import combat
from junqi.search.guard import after, entrances


def candidate(board, last, old):
    return (
        last[0] == 1
        and last[3] == 1
        and last[2] >= 30
        and not board[old[1]]
        and 10 in board
    )


def stopped(b, source, rank):
    return any(j == source and combat(b[i], rank) != 2 for i, j in moves(b, 0))


def captures(b, source, rank):
    for i, j in moves(b, 1):
        if i == source and 1 <= b[j] <= 11 and combat(rank, b[j]) == 1:
            yield j, after(b, i, j)


def exposed(v, old, ranks):
    """Two consecutive takes if left alone. No claim of a forced win."""
    if not ranks or min(ranks) < 6 or max(ranks) > 9:
        return ()
    k = v.history[-1][2]
    rank = min(ranks)
    b = after(list(v.board), *old)
    b[k] = -rank
    gate = entrances(b.index(12))
    if stopped(b, k, rank):
        return ()
    paths = []
    for j, r in captures(b, k, rank):
        if stopped(r, j, rank):
            continue
        for t, u in captures(r, j, rank):
            if (
                t in gate
                and not stopped(u, t, rank)
                and (t, b.index(12)) in moves(u, 1)
            ):
                paths.append((j, t))
    return tuple(sorted(paths))


@dataclass(frozen=True)
class Screen:
    move: Action
    paths: tuple[Action, ...]
    depth: int


def ready(v, move, paths, rank):
    """The camp attacks the source and can trade on every threatened first take."""
    k = v.history[-1][2]
    i, j = move
    if v.board[i] != 10 or j not in CAMPS or v.board[j]:
        return False
    b = after(list(v.board), i, j)
    b[k] = -rank
    if (j, k) not in moves(b, 0):
        return False
    squares = {x for x, _ in paths}
    # Do not count a threat that only existed because the original
    # move placed a victim on an otherwise empty square.
    defended = {x for x, u in captures(b, k, rank) if (j, x) in moves(u, 0)}
    return squares <= defended


@torch.no_grad()
def propose(actor, v, old):
    play.p.check(v)
    if old not in v.actions:
        raise ValueError("illegal original move")
    if not v.history or not candidate(v.board, v.history[-1], old):
        return None
    options = [m for m in v.actions if v.board[m[0]] == 10 and m[1] in CAMPS]
    if not options:
        return None
    g = play.p.Defence(v).guard
    if g.forced or g.danger or g.probes:
        return None
    ranks = g.known[v.history[-1][2]]
    paths = exposed(v, old, ranks)
    if not paths:
        return None
    pool = [
        m
        for m in options
        if m != old and m in g.allowed and ready(v, m, paths, min(ranks))
    ]
    if not pool:
        return None
    prior = dict(zip(v.actions, play.p.neural_prior(actor, v), strict=True))
    for m in sorted(pool, key=prior.get, reverse=True):
        if (depth := play.horizon(v, old, m)) >= 2:
            return Screen(m, paths, depth)
    return None


class Player:
    """Change at most one decision. Preserve any ongoing 140 plan."""

    def __init__(self, base, *, same_piece=False):
        self.same_piece = same_piece
        self.base, self.actor = base, base.actor

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        s = state or play.Pending()
        a, post = self.base.step(own, seat, first, h, s.base)
        if s.considered or not h or h[-1][3] != 1:
            return a, play.Pending(post, s.considered)
        v = reconstruct(own, seat, first, h)
        old = rotate(a, seat)
        q = propose(self.actor, v, old)
        if (
            q
            and s.base == post == play.State()
            and (not self.same_piece or q.move[0] == old[0])
        ):
            a = rotate(q.move, seat)
        return a, play.Pending(post, q is not None)
