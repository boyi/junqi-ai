"""Offline first-offer policy using only private setup and public events."""

import json
from dataclasses import dataclass, field

import torch

from junqi.agents import reserve
from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.models.regroup import features, offer, repeat, restore, switch


@dataclass(frozen=True)
class State:
    inner: reserve.State = field(default_factory=reserve.State)
    used: bool = False
    staged: bool = False


class Player:
    def __init__(self, root=reserve.ROOT, *, mode="staged"):
        self.base = reserve.Player(root)
        self.mode = mode
        self.net = restore(json.loads((root / "configs/regroup125.json").read_text()))

    @torch.no_grad()
    def step(self, own, side, first, events, pending=None):
        s = State() if pending is None else pending
        if not isinstance(s, State):
            raise TypeError("invalid game state")
        move, inner = self.base.step(own, side, first, events, s.inner)
        if s.used:
            return move, State(inner, True)
        v = reconstruct(own, side, first, events)
        old = rotate(move, side)
        if repeat(v, old):
            prior = neural_prior(self.base.actor, v)
            pair = offer(v, old, prior)
            if pair:
                k, guard = pair
                x = features(v, prior, old, k, guard)
                if switch(self.mode, self.net, x, s.staged):
                    move = rotate(v.actions[k], side)
                return move, State(inner, True)
        staged = (
            s.inner.until is None
            and inner.until is not None
            and inner.until > len(events)
            and v.board[old[0]] == 10
            and not v.board[old[1]]
        )
        return move, State(inner, False, staged)
