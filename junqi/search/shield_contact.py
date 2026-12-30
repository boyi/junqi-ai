"""A cheaper challenge to a mobile unknown, without relaxing flag defence."""

from typing import NamedTuple

import torch

from junqi._engine import moves
from junqi.envs.game import reconstruct, rotate
from junqi.models.contact_risk import eligible, features, forecast, restore
from junqi.search import counter, recall
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.siege import prove


class Challenge(NamedTuple):
    move: tuple[int, int]
    risk: float
    reason: str


def screens(board, old, m):
    """A hypothetical bomb can hit the screen but no longer the officer."""
    i, j = old
    a, b = m
    if board[b] or i == a:
        return False
    test = list(board)
    test[j] = -10
    if (j, i) not in moves(test, 1):
        return False
    test[b], test[a] = test[a], 0
    replies = moves(test, 1)
    if (j, i) in replies or (j, b) not in replies:
        return False
    # If the intruder is instead an officer and wins, we can take it back.
    test[b], test[j] = -2, 0
    return (i, b) in moves(test, 0)


def alternatives(v, old):
    i, j = old
    for a, b in v.actions:
        if 2 <= v.board[a] <= v.board[i] - 2 and (
            b == j or screens(v.board, old, (a, b))
        ):
            yield (a, b)


def change(actor, nets, v, old, state=counter.EMPTY, *, loose=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposed move")
    if state.replies or not eligible(v, old):
        return
    i, j = old
    if not loose and v.board[i] < 7:
        return
    pool = list(alternatives(v, old))
    if not pool:
        return
    row = features(actor, v, old)
    if row is None:
        return
    static, path = row
    risk = forecast(nets, static, path) if nets else static[1]
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.mates or g.wins:
        return
    reason = "contact"
    if loose and risk >= 0.60:
        pass
    elif not loose and risk >= 0.80 and any(m[1] == j for m in pool):
        pool = [m for m in pool if m[1] == j]
    else:
        # Stress the one identity that defeats an otherwise superior last
        # officer. Only interpose, never offer a speculative direct trade.
        if not (
            i >= 40
            and j >= 40
            and v.history[-1][2] == j
            and 7 <= v.board[i]
            and sum(7 <= r <= 9 for r in v.board) == 1
            and all(r == 10 or r < v.board[i] for r in g.known[j])
        ):
            return
        pool = [m for m in pool if m[1] != j]
        reason = "last"
    if not pool:
        return
    safe = choices(v, guard=g) - g.hangs
    pool = [m for m in pool if m in safe and (m[1] == j or v.quiet < 68)]
    for m in sorted(pool, key=lambda m: (m[1] != j, v.board[m[0]], m)):
        if not d.check([m], 3, True):
            continue
        if state.remaining and not prove(v, d, m, state.remaining, True):
            continue
        return Challenge(m, risk, reason)


def decide(actor, nets, v, state=counter.EMPTY, *, loose=False):
    _, q, _ = recall.decide(actor, v, state)
    if q.kind in ("base", "siege"):
        selected = change(actor, nets, v, q.move, state, loose=loose)
        if selected:
            return q, counter.Turn(selected.move, q.state, selected.reason), selected
    return q, q, None


class ContactPlayer(recall.RecallPlayer):
    def __init__(self, path, weights):
        super().__init__(path)
        self.nets = restore(
            torch.load(weights, map_location="cpu", weights_only=True), "track"
        )

    def step(self, own, side, first, events, state=counter.EMPTY):
        v = reconstruct(own, side, first, events)
        _, q, _ = decide(self.actor, self.nets, v, state)
        return rotate(q.move, side), q.state
