"""Assign two bombs using just the acting player's observation."""

import torch

from junqi._engine import moves
from junqi.envs.game import BASES, reconstruct, rotate
from junqi.models import assignment as value
from junqi.models.strike import LIMIT
from junqi.search import advance140, pursuit, strike
from junqi.search.paired_reply import check


def coverage(v, m):
    """Immediate targets after the mutual destruction, before any reply."""
    check(v)
    if not strike.eligible(v, m):
        raise ValueError("expected a bomb attack outside headquarters")
    i, j = m
    b = list(v.board)
    b[i] = b[j] = 0
    if 10 not in b:
        return frozenset()
    other = b.index(10)
    return frozenset(
        z for a, z in moves(b, 0) if a == other and b[z] == -13 and z not in BASES
    )


def swap(v, m):
    if not strike.eligible(v, m):
        return
    i, j = m
    alt = next(
        ((a, j) for a, z in v.actions if z == j and i != a and v.board[a] == 10),
        None,
    )
    if not alt:
        return
    before, after = coverage(v, m), coverage(v, alt)
    if (before < after or after < before) and alt in pursuit.screen(
        v, m, [alt], require_three=True
    ):
        return alt, "more" if before < after else "less"


def relay(v, original, proposal):
    """When retargeting, leave the first target within reach if possible."""
    check(v)
    if not proposal or proposal[1] != "retarget":
        return proposal
    (i, j), _ = proposal
    if original[1] not in coverage(v, (i, j)):
        for a, z in v.actions:
            if z == j and a != i and v.board[a] == 10:
                alt = (a, j)
                if original[1] in coverage(v, alt) and alt in pursuit.screen(
                    v, original, [alt], require_three=True
                ):
                    return alt, "relay"
    return proposal


class Player:
    """'both' collects counterfactual outcomes for either direction offline."""

    def __init__(self, base, mode="more", model=None):
        if mode in ("relay", "value") and model is None:
            raise ValueError("missing model")
        self.model = model
        if mode not in ("both", "more", "less", "relay", "value"):
            raise ValueError("unknown assignment")
        self.base, self.mode = base, mode

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        state = pending or strike.State()
        move, post = self.base.step(own, seat, first, h, state.base)
        if (
            not state.changed
            and not state.declined
            and len(h) < LIMIT
            and state.base == post == advance140.State()
        ):
            v = reconstruct(own, seat, first, h)
            m = rotate(move, seat)
            if self.mode == "relay":
                choice = relay(
                    v, m, strike.alternative(self.base.actor.search, self.model, v, m)
                )
            else:
                choice = swap(v, m)
            if choice and self.mode == "value":
                x = value.features(self.base.actor.search, v, m, *choice)
                if not self.model.accept(x):
                    return move, strike.State(post)
            if choice and self.mode in ("both", "relay", "value", choice[1]):
                return rotate(choice[0], seat), strike.State(post, True)
        return move, strike.State(post, state.changed, state.declined)
