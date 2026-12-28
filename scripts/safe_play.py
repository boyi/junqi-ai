"""035: keep the live-belief choice unless public evidence warrants a correction."""

import argparse
from pathlib import Path

import torch

from junqi.search.safety import correct
from junqi.training.storage import save
from scripts.counterfactual import network as bomb_net
from scripts.formation_belief import Belief
from scripts.joint_play import Joint
from scripts.live_belief import Live, LivePlayer, network


class Safe(Live):
    def __init__(self, payload):
        self.threshold = 0.0
        self.head = bomb_net()
        self.head.load_state_dict(payload["bomb"])
        self.delta = network()
        self.delta.load_state_dict(payload["delta"])
        self.cuts = payload["cuts"]
        self.belief = Belief()
        self.belief.load_state_dict(payload["belief"])

    def refine(self, actor, v, prior):
        original = super().refine(actor, v, prior)
        return correct(v, original, prior)


def restore(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["kind"] != "guard034":
        raise ValueError("expected 034 diagnostic checkpoint")
    actor = Joint()
    actor.load_state_dict(payload["actor"])
    actor.search = Safe(payload)
    return actor.eval()


def package(base, bomb, previous, root, out):
    actor = LivePlayer(base, bomb, previous, root).actor
    search = actor.search
    save(
        out,
        dict(
            kind="guard034",
            actor=actor.state_dict(),
            bomb=search.head.state_dict(),
            delta=search.delta.state_dict(),
            belief=search.belief.state_dict(),
            cuts=search.cuts,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "bomb", "previous", "root", "out"):
        p.add_argument(name, type=Path)
    package(**vars(p.parse_args()))
