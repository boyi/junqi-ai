"""Estimate a quiet move by integrating the likely consequences of public replies."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.models import rival
from junqi.search import margin, price
from junqi.search.evidence import combat
from junqi.search.guard import after, entrances
from junqi.search.paired_reply import check

WIDTH = rival.WIDTH + 12


@dataclass(frozen=True)
class Options:
    state: tuple
    actions: tuple
    rows: torch.Tensor


def branch(b, move, reply, weights, home):
    """Capture, possible recapture, then reach with one more straight move.

    The ordinary mover below only represents geometry. It cannot take engineer
    detours, supply an actual enemy identity, or decide a battle.
    """
    gap, dst = move
    i, j = reply
    target = b[j]
    crossed = (i % 5 == gap % 5 == j % 5 or i // 5 == gap // 5 == j // 5) and min(
        i, j
    ) < gap < max(i, j)
    tmp = after(b, i, j)
    defender = max((tmp[k] for k, x in moves(tmp, 0) if x == j), default=0)
    survive = free = 0.0
    for rank, mass in enumerate(weights, 1):
        if not mass or (target and combat(rank, target) not in (1, 4)):
            continue
        survive += mass
        if not defender or combat(defender, rank) == 2:
            free += mass
    if j in BASES or not survive:
        onward = set()
    else:
        # Do not grant this reply moves by some other piece.
        tmp[j] = -2
        onward = {k for x, k in moves(tmp, 1) if x == j}
    back = [k for k in onward if k >= 50]
    targets = [b[k] for k in onward if b[k] > 0]
    return (
        crossed,
        j == gap,
        5 <= target <= 8,
        survive,
        free,
        free * (5 <= target <= 8),
        free * (j >= 50),
        len(back) / 10,
        len(home & onward) / 3,
        any(5 <= r <= 8 for r in targets),
        dst in onward,
        max(targets, default=0) / 12,
    )


@torch.no_grad()
def encode(actor, v, move):
    check(v)
    state = price.features(v, move)
    i, j = move
    b = after(list(v.board), i, j)
    history = (*v.history, (0, i, j, 0, v.board[i], -1, -1))
    actions, x = rival.encode(actor.search, b, history, v.quiet + 1)
    if not actions:
        # No possible opponent move is a win by immobilization.
        return Options(state, (), x.new_empty((0, WIDTH)))
    if v.quiet >= 69:
        raise ValueError("no ongoing reply")
    priors = rival.priors(x).tolist()
    home = entrances(b.index(12))
    extra = [branch(b, move, a, p, home) for a, p in zip(actions, priors, strict=True)]
    rows = torch.cat((x, torch.tensor(extra, dtype=x.dtype)), 1)
    return Options(state, actions, rows)


def compare(actor, nets, v, q):
    from junqi.models import aftermath as model

    if q.old == q.new:
        raise ValueError("expected distinct candidates")
    arms = [encode(actor, v, m) for m in (q.old, q.new)]
    return arms, [model.estimate(nets, x) for x in arms]


class Player(margin.Player):
    def __init__(self, base, nets, mode="reply"):
        from junqi.models import aftermath as model

        if mode not in model.MODES:
            raise ValueError("bad reply mode")
        super().__init__(base, nets)
        self.mode = mode

    def select(self, v, q):
        from junqi.models import aftermath as model

        _, pair = compare(self.actor, self.net, v, q)
        return model.select(pair, self.mode)
