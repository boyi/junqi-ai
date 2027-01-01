"""Avoid risking a mover for at most a trade when it can safely step aside."""

from dataclasses import dataclass
from functools import partial

import torch

from junqi._engine import moves
from junqi.envs.game import BASES, Action
from junqi.search import active, outlast, quiet_tempo
from junqi.search.endgame import mobile
from junqi.search.evidence import combat
from junqi.search.guard import after


@dataclass(frozen=True)
class Retreat:
    old: Action
    move: Action
    ranks: tuple[int, ...]
    movers: int


def uncertain(rank, ranks):
    """Even a bomb or an equal rank can be useful as a certain trade."""
    return {combat(rank, other) for other in ranks} == {2, 3}


def long_exit(v, m):
    """On the board just after retreat, can this piece still travel beyond a neighbour?"""
    i, j = m
    b = after(list(v.board), i, j)
    return any(
        x == j
        and not b[y]
        and y != i
        and max(abs(x // 5 - y // 5), abs(x % 5 - y % 5)) > 1
        for x, y in moves(b, 0)
    )


@torch.no_grad()
def propose(actor, v, old, *, reach=False):
    active.p.check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    i, j = old
    if v.board[j] != -13 or v.board[i] >= 10 or v.quiet >= 65:
        return None
    count = mobile(v.board, 0)
    if not 2 <= count <= 6:
        return None
    d = active.p.Defence(v)
    g = d.guard
    if (
        g.forced
        or g.danger
        or g.probes
        or not uncertain(v.board[i], g.known[j])
        or active.p.blockade.analyze(v, old).can_win
        or active.p.prove(v, g.known)[1]
    ):
        return None
    pool = [
        m
        for m in v.actions
        if m[0] == i
        and not v.board[m[1]]
        and m[1] not in BASES
        and m in g.allowed
        and m not in g.hangs
        and not any(z == m[1] for _, z, _ in outlast.hazards(v, m, g.known))
    ]
    if pool:
        prior = dict(zip(v.actions, active.p.neural_prior(actor, v), strict=True))

        def key(m):
            return (reach and long_exit(v, m), prior[m])

        for m in sorted(pool, key=key, reverse=True):
            if active.options(d, [m], 2, True):
                return Retreat(old, m, tuple(sorted(g.known[j])), count)
    return None


def cost(v, q):
    """Can stepping aside expose a teammate or sacrifice a route opened by a trade?"""
    active.p.check(v)
    known = active.p.Defence(v).guard.known
    danger = outlast.hazards(v, q.move, known) - outlast.threats(v.board, known)
    if danger:
        return "exposed"
    flag = next((i for i in (1, 3) if known.get(i) == {12}), None)
    if flag is None:
        return None
    # Optimistic trade: both fighters disappear. Do not award a hidden
    # defender's identity to any other token. Only the public mask is used.
    i, j = q.old
    trade = list(v.board)
    trade[i] = trade[j] = 0
    retreat = after(list(v.board), *q.move)

    def distance(board, clock, k):
        return quiet_tempo.distance(
            board, known, flag, clock, k, speculative=True, limit=4
        )

    for k, r in enumerate(trade):
        if (
            1 <= r <= 10
            and k not in BASES
            and distance(trade, 0, k) < distance(retreat, v.quiet + 1, k)
        ):
            return "route"
    return None


def protected(v, q):
    return not cost(v, q)


def player(base, *, reach=False, protect=False):
    return active.Player(
        base,
        proposal=partial(propose, reach=reach),
        accept=protected if protect else None,
    )
