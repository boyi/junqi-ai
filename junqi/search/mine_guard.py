"""Defend a flag mine when a potential engineer has just moved into range."""

from dataclasses import dataclass

import torch

from junqi._engine import coverage_status, extended_defence
from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, View, reconstruct, rotate
from junqi.search import advance140, intercept, rail_alarm, route_attack
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


def exposed(board, old, quiet, arrival):
    """Cheap geometry check for both live play and offline screening."""
    if quiet >= 66 or board[old[1]] != 0:
        return False
    gate = board.index(12) - 5
    if board[gate] != 11 or board[arrival] != -13:
        return False
    b = list(board)
    b[old[1]], b[old[0]] = b[old[0]], 0
    return rail_alarm.direct(b, arrival, gate, {})


def newly_open(v):
    """The same piece could not reach the mined entrance before its move."""
    _, x, y, _, captured, *_ = v.history[-1]
    gate = v.board.index(12) - 5
    before = list(v.board)
    before[x], before[y] = -13, captured
    return rail_alarm.reaches(v.board, y, gate) and not rail_alarm.reaches(
        before, x, gate
    )


def alarm(v, old, *, all_arrivals=False):
    """Certify danger conditional on one feasible rank, never the true army."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    if not v.history or len(v.actions) < 2:
        return
    side, _, x, *_ = v.history[-1]
    if side != 1 or not exposed(v.board, old, v.quiet, x):
        return
    if not all_arrivals and not newly_open(v):
        return
    return _conditional(v, old, x)


def _conditional(v, old, x):
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes or 1 not in g.known[x]:
        return
    gate = v.board.index(12) - 5
    b = list(v.board)
    b[old[1]], b[old[0]] = b[old[0]], 0
    # A recapture or immediate flag race refutes this specific line.
    if not rail_alarm.direct(b, x, gate, g.known):
        return
    conditional = d.masks.copy()
    conditional[x] = 1 << 1
    if extended_defence(v.board, conditional, v.quiet, old, 2, False, 50000):
        return d


def holds(d, action, depth, budget=16000):
    v = d.v
    # Restore ALL supported ranks. None (cutoff) cannot justify a defence.
    return coverage_status(v.board, d.masks, v.quiet, action, depth, budget) is True


def candidates(d):
    v = d.v
    return [
        m
        for m in v.actions
        if not v.board[m[1]] and m in d.guard.allowed and m not in d.guard.hangs
    ]


def options(v, old, *, all_arrivals=False):
    d = alarm(v, old, all_arrivals=all_arrivals)
    if d is None:
        return []
    return [m for m in candidates(d) if m != old and holds(d, m, 3)]


def release(v, move, token):
    """When the original potential engineer is still alive, check the exit."""
    check(v)
    if move not in v.actions:
        raise ValueError("illegal release")
    x = Evidence(v.history).location.get(token)
    if x is None or not exposed(v.board, move, v.quiet, x):
        return []
    d = _conditional(v, move, x)
    if not d:
        return []
    return [m for m in candidates(d) if m != move and holds(d, m, 2)]


def choose(actor, v, pool):
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    return max(pool, key=prior.__getitem__)


@dataclass(frozen=True)
class Pending:
    """Remaining decisions, optionally tracking the original public piece."""

    base: advance140.State
    root: View
    move: Action
    depth: int
    token: int | None = None

    def validate(self, v):
        if self.depth not in (1, 2):
            raise ValueError("invalid defence horizon")
        advance140.Promise(self.root, self.move).depth(v)


def committed(state):
    return isinstance(state, route_attack.Proof) or (
        state is not None and (state.base is not None or state.promise is not None)
    )


class Player:
    """Wrap 180. The 181 challenge enables recheck, the fixed-horizon control does not."""

    def __init__(self, base, *, all_arrivals=False, recheck=False):
        self.recheck = recheck
        self.base = base
        self.all_arrivals = all_arrivals
        self.actor = base.base.actor

    def entry(self, v, old):
        return options(v, old, all_arrivals=self.all_arrivals)

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        duty = pending if isinstance(pending, Pending) else None
        state = duty.base if duty else pending
        if duty:
            v = reconstruct(own, seat, first, h)
            duty.validate(v)
        move, post = self.base.step(own, seat, first, h, state)
        if isinstance(post, route_attack.Proof):
            return move, post
        old = rotate(move, seat)
        if duty:
            new = intercept.finish(self.actor, v, old, duty.depth)
            depth = duty.depth - 1
            token = duty.token
            if (
                not depth
                and token is not None
                and not (committed(state) or committed(post))
            ):
                pool = release(v, new, token)
                if pool:
                    new = choose(self.actor, v, pool)
                    depth = 1
        else:
            if committed(state) or committed(post):
                return move, post
            v = reconstruct(own, seat, first, h)
            pool = self.entry(v, old)
            if not pool:
                return move, post
            new = choose(self.actor, v, pool)
            token = Evidence(v.history).at[v.history[-1][2]] if self.recheck else None
            depth = 2
        if new != old:
            # Discard plans initiated for a move we never played.
            post = advance140.State(
                warned=bool(state and state.warned), early=bool(state and state.early)
            )
        if depth:
            post = Pending(post, v, new, depth, token)
        return rotate(new, seat), post
