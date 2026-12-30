"""094. Extend a proven defence over several decisions in a single game."""

from typing import NamedTuple

from junqi._engine import extended_defence
from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import BASES, reconstruct, rotate
from junqi.models.policy import load_actor
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices


class Plan(NamedTuple):
    move: tuple[int, int]
    remaining: int
    depth: int


def eligible(v, move):
    return (
        not v.board[move[1]]
        and len(v.actions) > 1
        and v.quiet < 69
        and sum(x < 0 for x in v.board) <= 10
        and any(x < 0 and v.moved[i] and i not in BASES for i, x in enumerate(v.board))
    )


def prove(v, proof, move, depth, hold):
    budget = 1_000_000 if hold else (100_000 if depth == 4 else 550_000)
    return extended_defence(v.board, proof.masks, v.quiet, move, depth, hold, budget)


def plan(actor, v, old, remaining=0):
    """Use only the current observation and our own outstanding defensive horizon.

    A new intervention must defeat a common forcing line and hold against
    every observable reply. Later defences may require an actual sacrifice.
    """
    check(v)
    if old not in v.actions or type(remaining) is not int or not 0 <= remaining <= 4:
        raise ValueError("invalid move or remaining horizon")
    unchanged = Plan(old, 0, 0)
    if not remaining and not eligible(v, old):
        return unchanged
    d = Defence(v)
    if remaining:
        depth = remaining
        if prove(v, d, old, depth, True):
            return Plan(old, depth - 1, depth)
    else:
        depth = next((k for k in (4, 5) if prove(v, d, old, k, False)), 0)
        if not depth:
            return unchanged

    allowed = choices(v, guard=d.guard)
    if remaining:
        candidates = set(v.actions) - {old}
    else:
        candidates = {
            m for m in allowed - d.guard.hangs if not v.board[m[1]] and m != old
        }
        # A three-turn proof is a cheap filter. An inconclusive search
        # cannot justify a switch or certify an opponent win.
        candidates = d.check(sorted(candidates), 3, True)
        if not candidates:
            return unchanged
    prior = neural_prior(actor, v)
    order = sorted(
        (i for i, m in enumerate(v.actions) if m in candidates),
        key=lambda i: (v.actions[i] not in allowed, -prior[i], i),
    )
    for i in order:
        m = v.actions[i]
        if prove(v, d, m, depth, True):
            return Plan(m, depth - 1, depth)
    if remaining:
        raise ArithmeticError("could not reproduce the certified continuation")
    return unchanged


def propose(actor, v, remaining=0):
    p = probabilities(actor, v)
    old = v.actions[p.index(max(p))]
    return old, plan(actor, v, old, remaining)


class SiegePlayer:
    """Start at zero. Feed the returned horizon to this side on its next turn."""

    def __init__(self, path):
        self.actor = load_actor(path)

    def step(self, own, side, first, events, remaining=0):
        v = reconstruct(own, side, first, events)
        _, result = propose(self.actor, v, remaining)
        return rotate(result.move, side), result.remaining
