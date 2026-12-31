"""Stress an apparent recapture with an immediate second senior loss."""

from math import fsum
from typing import NamedTuple

import torch

from junqi._engine import moves
from junqi.envs.game import reconstruct, rotate
from junqi.models.bomb_value import posterior
from junqi.search import bomb_plan, counter, recall
from junqi.search.bomb_choice import offer
from junqi.search.evidence import Evidence
from junqi.search.exchange import trade
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


class Threat(NamedTuple):
    move: tuple[int, int]
    ranks: tuple[int, ...]
    second: tuple[tuple[int, int], ...]
    margin: float


def candidate(v, old):
    i, j = old
    return (
        v.board[i] in (7, 8)
        and v.board[j] == -13
        and 10 in v.board
        and bool(v.history)
        and v.history[-1][0] == 1
        and v.history[-1][2:4] == (j, 1)
    )


def follow(v, old, rank):
    """The losing attacker vacates its square, which can open a rail."""
    check(v)
    i, j = old
    if not v.board[i] < rank <= 9:
        return ()
    b = list(v.board)
    b[i], b[j] = 0, -rank
    risk = []
    for x, y in moves(b, 1):
        if x != j or not 7 <= b[y] < rank:
            continue
        after = b.copy()
        after[j], after[y] = 0, -rank
        if not any(o == y and after[a] >= rank for a, o in moves(after, 0)):
            risk.append(y)
    return tuple(sorted(risk))


@torch.no_grad()
def assess(actor, v, old, *, strict=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if not candidate(v, old):
        return
    i, j = old
    pair = offer(actor, v, old)
    if not pair:
        return
    ev = Evidence(v.history, stable_sampling=True)
    ranks = tuple(sorted(supported(ev)[j]))
    possible = {r: follow(v, old, r) for r in ranks}
    if not any(possible.values()):
        return
    p = posterior(actor, v, ev, j, ranks)
    cost = actor.search.material
    # Stress test, not a calibrated win probability. Assume an able opponent
    # can take the costliest exposed officer. Do not count two replies at once.
    gains = [
        trade(10, r, cost)
        - trade(v.board[i], r, cost)
        + max((cost[v.board[y]] for y in possible[r]), default=0.0)
        for r in ranks
    ]
    margin = fsum(x * y for x, y in zip(gains, p, strict=True))
    # In the conservative variant the follow-up must not be the only
    # reason the exchange looks favourable. The opponent can decline it.
    if strict:
        direct = fsum(
            prob * (trade(10, r, cost) - trade(v.board[i], r, cost))
            for prob, r in zip(p, ranks, strict=True)
        )
        if direct <= 0:
            return
    if margin > 0:
        return Threat(
            pair.bomb, ranks, tuple((r, y) for r in ranks for y in possible[r]), margin
        )


def decide(actor, v, state=bomb_plan.EMPTY, *, strict=False):
    check(v)
    _, ref, _ = recall.decide(actor, v, state.defence)
    if state == bomb_plan.EMPTY and ref.kind == "base":
        alert = assess(actor, v, ref.move, strict=strict)
        if alert:
            return ref, alert.move, bomb_plan.State(counter.EMPTY, True), alert
    return ref, ref.move, bomb_plan.State(ref.state, state.used), None


class DoublePlayer(recall.RecallPlayer):
    def step(self, own, side, first, events, state=bomb_plan.EMPTY):
        v = reconstruct(own, side, first, events)
        _, move, nxt, _ = decide(self.actor, v, state, strict=True)
        return rotate(move, side), nxt
