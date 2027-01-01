"""Protect against a failed flag attack when a longer defence is available."""

from dataclasses import dataclass, field

import torch

from junqi.envs.game import Action, reconstruct, rotate
from junqi.search import entry_follow as follow
from junqi.search import intercept as defence
from junqi.search.advance140 import State
from junqi.search.choice_attack import MINES, distribution

MODES = ("single", "cover", "risk", "pressure")


@dataclass(frozen=True)
class Offer:
    old: Action
    move: Action
    before: int
    depth: int
    mine: float
    covered: bool
    replies: int
    proved: int

    def accepts(self, mode):
        if mode not in MODES:
            raise ValueError("unknown attack policy")
        if mode in ("single", "cover") or self.before == 0:
            return True
        # Give up a conditional forced win only at two-to-one mine odds.
        threshold = 2 / 3 if mode == "pressure" and self.covered else 0.5
        return self.mine >= threshold


def possible(board, old, quiet):
    i, j = old
    return (
        quiet < 65
        and 2 <= board[i] <= 9
        and board[j] == -13
        and -12 in board
        and j in follow.entrances(board.index(-12))
    )


def depth(d, m):
    return next((k for k in (3, 2, 1) if defence.holds(d, [m], k)), 0)


@torch.no_grad()
def propose(base, v, old):
    follow.check(v)
    if old not in v.actions:
        raise ValueError("expected legal original")
    if not possible(v.board, old, v.quiet):
        return None
    j = old[1]
    d = defence.Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes or 11 not in g.known[j]:
        return None
    threat = follow.inspect(v, old)
    if (
        not threat
        or threat.certain
        or defence.blockade.analyze(v, old).can_win
        or defence.prove(v, g.known)[1]
    ):
        return None
    before = depth(d, old)
    if before == 3:
        return None
    pool = [
        m
        for m in v.actions
        if m in g.allowed
        and m not in g.hangs
        and (not v.board[m[1]] or (v.board[m[0]] == 1 and m[1] == j))
    ]
    prior = dict(zip(v.actions, defence.neural_prior(base.actor, v), strict=True))
    pool.sort(key=lambda m: (m[1] == j, prior[m]), reverse=True)
    for k in range(3, before, -1):
        for m in pool:
            if not defence.holds(d, [m], k):
                continue
            mine = float(distribution(base.base.nets, v.history) @ MINES[:, j].double())
            return Offer(
                old,
                m,
                before,
                k,
                mine,
                threat.covered,
                len(threat.counters),
                sum(z is not None for z in threat.counters.values()),
            )
    return None


@dataclass(frozen=True)
class Pending:
    base: State = field(default_factory=State)
    offer: Offer | None = None
    remaining: int = 0


class Player:
    """One opportunity per game. Only the match owns the defence commitment."""

    def __init__(self, base, mode="pressure"):
        if mode not in MODES:
            raise ValueError("unknown policy")
        self.base = base
        self.actor = base.actor
        self.mode = mode

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        s = state or Pending()
        raw, post = self.base.step(own, seat, first, h, s.base)
        if s.offer and not s.remaining:
            return raw, Pending(post, s.offer)
        old = rotate(raw, seat)
        if s.remaining:
            v = reconstruct(own, seat, first, h)
            m = defence.finish(self.actor, v, old, s.remaining)
            return rotate(m, seat), Pending(
                post if m == old else State(), s.offer, s.remaining - 1
            )
        if s.base != State() or post != State() or old[1] >= 10:
            return raw, Pending(post)
        v = reconstruct(own, seat, first, h)
        q = propose(self.base, v, old)
        if q is None or not q.accepts(self.mode):
            return raw, Pending(post, q)
        return rotate(q.move, seat), Pending(
            post, q, 0 if self.mode == "single" else q.depth - 1
        )
