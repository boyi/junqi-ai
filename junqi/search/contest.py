"""Reconsider a blind rear attack only when an engineer can take that same cell."""

from dataclasses import dataclass

import torch

from junqi.models.contest import features, mix
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.habits import forecast
from junqi.search.horizon import permit
from junqi.search.posterior import eligible
from junqi.search.rescue import Defence


@dataclass(frozen=True)
class Estimate:
    move: tuple[int, int]
    p: float
    empty: float
    mined: float
    gain: float


def allowed(v, guard, first, other):
    if not eligible(v, guard, first) or not permit(v, guard, (first, other)):
        return False
    if first in terminal_moves(v, guard)[0] or first in prove(v, guard.known)[1]:
        return False
    proof = Defence(v, guard)
    for depth in (1, 2, 3):
        if proof.check([other], depth, False):
            return False
        if proof.check([first], depth, True) and not proof.check([other], depth, True):
            return False
    return True


@torch.no_grad()
def assess(search, v, first):
    i, j = first
    if (
        j >= 10
        or j in (1, 3)
        or not 7 <= v.board[i] <= 9
        or v.board[j] != -13
        or v.moved[j]
    ):
        return None
    # Use exactly the same tie break as for generating training prefixes.
    other = min(
        (m for m in v.actions if m[1] == j and v.board[m[0]] == 1), default=None
    )
    if other is None:
        return None
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    if not allowed(v, guard, first, other):
        return None
    probs = forecast(search.formation, v, ev, search.habit)
    x, p = features(v, guard, first, other, probs)
    gains = search.contest(torch.tensor([x], dtype=torch.float32))[0]
    return Estimate(other, p, *gains.tolist(), float(mix(gains, p)))


def reconsider(search, v, scores):
    top = max(scores)
    if scores.count(top) != 1:
        return scores
    first = v.actions[scores.index(top)]
    estimate = assess(search, v, first)
    if estimate is None or estimate.gain <= search.contest_margin:
        return scores
    return [float(m == estimate.move) for m in v.actions]
