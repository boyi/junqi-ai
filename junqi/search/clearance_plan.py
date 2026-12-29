"""Prefer a mine approach only when it preserves flag play and gains terminal points."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.models.clearance_value import encode, validate, value
from junqi.search.access import offers
from junqi.search.access_choice import replayed
from junqi.search.escort import strips_cover
from junqi.search.guard import after
from junqi.search.support import comparison
from junqi.search.timing import TimingSearch


def delays(board, known, old, stage):
    """An attack next turn is valuable even if the opponent can try to stop it."""
    flags = {j for j, ranks in known.items() if ranks == {12}}
    if not flags:
        return False

    def attack(m):
        return any(j in flags for _, j in moves(after(list(board), *m), 0))

    return attack(old) and not attack(stage)


@dataclass(frozen=True)
class Plan:
    target: int
    original: tuple[int, int]
    protected: tuple[int, int] | None
    features: tuple[float, ...] | None
    gain: float | None
    selected: tuple[int, int] | None


class ClearanceSearch(TimingSearch):
    def __init__(self, payload, *, unscored=False):
        parent = dict(payload)
        self.weights = validate(parent.pop("clearance084", None))
        super().__init__(parent)
        self.unscored = unscored

    @torch.no_grad()
    def evaluate(self, v, old, prior, prepared=None):
        prepared = offers(v, old) if prepared is None else prepared
        if not prepared:
            return None
        ref = comparison(self.layout_net, self.forecasts, v, old, prior, prepared)
        if ref is None:
            return None
        j, m, _, z = ref
        if z[1] or z[3] < 0:
            return None
        _, guard, _, _, safe = prepared
        order = dict(zip(v.actions, prior, strict=True))
        # Fall through to another path only for a concrete flag constraint.
        # Fitting used one prior-selected proposal, not a maximum over noisy scores.
        for h in sorted(safe[j], key=order.__getitem__, reverse=True):
            if (
                replayed(v, h)
                or delays(v.board, guard.known, old, h)
                or strips_cover(guard, old, h, j)
            ):
                continue
            if self.unscored:
                return Plan(j, m, h, None, None, h)
            x = encode(self, v, prepared, old, h, j, prior)
            gain = value(self.weights, x)
            return Plan(j, m, h, x, gain, h if gain > 0 else None)
        return Plan(j, m, None, None, None, None)
