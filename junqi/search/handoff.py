"""One opportunity to open a line for another piece. No plan after the first fork."""

from dataclasses import dataclass, field

import torch

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS, Action, reconstruct, rotate
from junqi.search import advance140, pursuit
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


@dataclass(frozen=True)
class Offer:
    old: Action
    move: Action
    officers: tuple[int, ...]


def shots(board, actions, target):
    return {x for x, j in actions if j == target and 5 <= board[x] <= 9}


def lanes(v, old):
    """New attacks in the absence of a reply. The target is still in place."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference move")
    x, j = old
    if v.board[x] != 10 or v.board[j] != -13 or j in BASES:
        return {}
    direct = shots(v.board, v.actions, j)
    result = {}
    for a in v.actions:
        if a[0] != x or a[1] not in CAMPS or v.board[a[1]]:
            continue
        b = after(list(v.board), *a)
        new = shots(b, moves(b, 0), j) - direct
        if new:
            result[a] = tuple(sorted(new))
    return result


def eligible(board, moved, m):
    x, j = m
    return (
        board[x] == 10
        and j < 30
        and board[j] == -13
        and j not in BASES
        and not moved[j]
    )


def offer(v, old):
    check(v)
    if not v.history or v.quiet >= 60 or not eligible(v.board, v.moved, old):
        return
    options = lanes(v, old)
    if not options:
        return
    g = Guard(v, Evidence(v.history))
    if g.forced or g.probes or g.danger:
        return
    candidates = [a for a in options if a in g.allowed and not conceded(g, a)]
    screened = pursuit.screen(v, old, candidates) if candidates else set()
    held = Defence(v, g).check(sorted(screened), 3, True) if screened else set()
    if not held:
        return
    # Prefer a line with more alternatives, then a stronger follower.
    a = min(
        held, key=lambda m: (-len(options[m]), -max(v.board[x] for x in options[m]), m)
    )
    return Offer(old, a, options[a])


def contest(v, q):
    """Preserve a certain commander exchange that no follower can match."""
    check(v)
    ranks = Guard(v, Evidence(v.history)).known[q.old[1]]
    return ranks != {9} or any(v.board[i] == 9 for i in q.officers)


@dataclass(frozen=True)
class State:
    base: advance140.State = field(default_factory=advance140.State)
    decided: bool = False


class Player:
    def __init__(self, base, decide=None):
        self.base, self.decide = base, decide

    def choose(self, v, q):
        return self.decide is None or self.decide(v, q)

    def commit(self, v, q):
        return State(decided=True)

    @torch.no_grad()
    def step(self, own, seat, first, events, pending=None):
        state = pending or State()
        m, post = self.base.step(own, seat, first, events, state.base)
        if not state.decided and state.base == post == advance140.State():
            v = reconstruct(own, seat, first, events)
            q = offer(v, rotate(m, seat))
            if q:
                if self.choose(v, q):
                    return rotate(q.move, seat), self.commit(v, q)
                return m, State(post, True)
        return m, State(post, state.decided)
