"""Offline fast player. Pass the returned counter to the next turn of this game."""

import json
from pathlib import Path

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.models.assault import attack, choose, restore
from junqi.models.choice_belief import load
from junqi.models.policy import encode, load_actor

ROOT = Path(__file__).resolve().parents[2]


class Player:
    def __init__(self, root=ROOT, *, limit=3):
        if type(limit) is not int or limit < 0:
            raise ValueError("invalid opportunity limit")
        self.limit = limit
        self.actor = load_actor(root / "junqi/web/tactic061.pt")
        del self.actor.search
        self.belief = load(root / "experiments/choice119.pt")
        self.model = restore(json.loads((root / "configs/assault123.json").read_text()))

    @torch.no_grad()
    def step(self, own, side, first, events, pending=None):
        count = 0 if pending is None else pending
        if type(count) is not int or not 0 <= count <= self.limit:
            raise ValueError("invalid game counter")
        v = reconstruct(own, side, first, events)
        logits = self.actor(encode([v], informed=True))[0]
        k = int(logits.argmax())
        if count < self.limit and attack(v, v.actions[k]):
            k, available = choose(
                v, logits.softmax(0).tolist(), self.belief, self.model
            )
            count += int(available)
        return rotate(v.actions[k], side), count
