"""Offline 124 policy. Keep the gate policy from 123-direct between bomb decisions."""

import json
from dataclasses import dataclass

import torch

from junqi.agents.assault import ROOT
from junqi.agents.assault import Player as Fast
from junqi.envs.game import reconstruct, rotate
from junqi.models import assault, reserve
from junqi.models.policy import encode


@dataclass(frozen=True)
class State:
    gates: int = 0
    until: int | None = None


class Player(Fast):
    def __init__(self, root=ROOT, *, broad=False):
        self.mode = "learned" if broad else "unseen"
        super().__init__(root)
        self.model = assault.restore(
            json.loads((root / "configs/assault123-direct.json").read_text())
        )
        self.duration = reserve.restore(
            json.loads((root / "configs/reserve124.json").read_text())
        )

    def pick(self, v, logits, mode, state, *, gates=True):
        k = int(logits.argmax())
        m = v.actions[k]
        count, until = state.gates, state.until
        if v.board[m[0]] == 10 and v.board[m[1]] == -13:
            alt, until = reserve.defer(
                v, logits.softmax(0).tolist(), self.duration, mode, until
            )
            if alt is not None:
                k = alt
        elif gates and count < self.limit and assault.attack(v, m):
            k, used = assault.choose(
                v, logits.softmax(0).tolist(), self.belief, self.model
            )
            count += int(used)
        return k, State(count, until)

    @torch.no_grad()
    def step(self, own, side, first, events, pending=None):
        state = State() if pending is None else pending
        if not isinstance(state, State):
            raise TypeError("invalid game state")
        v = reconstruct(own, side, first, events)
        logits = self.actor(encode([v], informed=True))[0]
        k, state = self.pick(v, logits, self.mode, state)
        return rotate(v.actions[k], side), state
