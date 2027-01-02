"""Diagnose an apparent diversion that leaves the original attack unchanged."""

from math import fsum

import torch

from junqi._engine import moves
from junqi.envs.game import reconstruct, rotate
from junqi.models.battle202 import beliefs
from junqi.models.flag_signal import public
from junqi.search import mine_guard, timing210
from junqi.search.evidence import combat
from junqi.search.opening_vote import mirror
from junqi.search.paired_reply import check
from junqi.search.reflection import action, square
from junqi.search.sampling import opening


def captures(actor, v, old, move):
    """Origins with a clean, more-likely-than-not capture of the moving piece.

    Bombs and engineers cannot cleanly beat a movable piece. All clean
    captures therefore have the same geometry and leave both flags hidden
    unless they were already public.
    """
    check(v)
    if move not in v.actions or old not in v.actions:
        raise ValueError("illegal comparison")
    a, target = old
    i, j = move
    if a == i or v.board[target] != -13 or v.board[j]:
        return ()
    board = [r if r >= 0 else -2 for r in v.board]
    board[i], board[j] = 0, board[i]
    origins = {x for x, y in moves(board, 1) if y == j and x != target}
    if not origins:
        return ()
    _, rows = beliefs(actor.search, v)
    return tuple(
        x
        for x in sorted(origins)
        if fsum(
            p for r, p in rows[x].items() if 2 <= r <= 9 and combat(r, board[j]) == 1
        )
        > 0.5
    )


def arguments(v):
    events = public(v)
    return [0] * 30 + opening(v)[30:], 0, events[0][0], events


def repeats(base, v, old, move, state, x):
    """Replay just the two hypothesized public events. Never instantiate a true army."""
    i, j = move
    own, seat, first, events = arguments(v)
    events.extend([[0, i, j, 0, -1, -1], [1, x, j, 1, -1, -1]])
    args = own, seat, first, events
    if old not in reconstruct(*args).actions:
        return False
    return base.step(*args, mine_guard.Pending(state, v, move, 2))[0] == old


@torch.no_grad()
def refutations(base, v, old, move, pending):
    """Repeat the original attack in every reflection that chose it.

    There is no active spatial plan at a decision where 210 can intervene.
    Any free incoming state carries only orientation-independent flags.
    """
    check(v)
    if not timing210.free(pending):
        raise ValueError("active plan")
    if v.board.index(12) == 56:
        roots = refutations(base, mirror(v), action(old), action(move), pending)
        return tuple(sorted(map(square, roots)))
    options = captures(base.actor, v, old, move)
    if not options:
        return ()
    comparable = []
    for flipped in (False, True):
        w = mirror(v) if flipped else v
        attack, quiet = (action(old), action(move)) if flipped else (old, move)
        original, state = base.step(*arguments(w), pending)
        if (
            original == attack
            and isinstance(state, timing210.State)
            and timing210.free(state)
        ):
            comparable.append((w, attack, quiet, state, flipped))
    if not comparable:
        raise ValueError("no matching reference action")
    return tuple(
        x
        for x in options
        if all(
            repeats(base, w, attack, quiet, state, square(x) if flipped else x)
            for w, attack, quiet, state, flipped in comparable
        )
    )


class Player:
    """Consume the intervention on veto and preserve the exact 191 state."""

    def __init__(self, base, nets, mode="route"):
        self.trial = timing210.Player(base, nets, mode)
        self.veto = ()

    def step(self, own, seat, first, h, pending=None):
        previously = self.trial.record
        raw, post = self.trial.step(own, seat, first, h, pending)
        if previously is None and self.trial.record is not None:
            _, old, d = self.trial.record
            if not d.attack and d.use(self.trial.mode):
                self.veto = refutations(
                    self.trial.base, post.root, old, d.move, pending
                )
                if self.veto:
                    return rotate(old, seat), post.base
        return raw, post
