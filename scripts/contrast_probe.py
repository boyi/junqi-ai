"""Measure the effect of deeper replies without reading the actual hidden layout."""

import argparse
import json
from pathlib import Path

import torch

from junqi.models.contrast import ContrastValue, rollout
from junqi.models.policy import load_actor
from junqi.search.commitment import MIN_GAIN, proposal
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.pursuit_pairs import load
from scripts.sampling_replay import observe


@torch.no_grad()
def predict(base, net, case, depths):
    v = observe(case["view"])
    plan = proposal(base, v, choose(base, v))
    if (
        not plan
        or plan["x"][0] >= 0.8
        or list(map(list, plan["moves"])) != case["moves"]
    ):
        raise ValueError("entry pair differs from the frozen decision")
    for depth in depths:
        x = rollout(base, v, plan["moves"], full_through=depth)
        gain, battle = net(x[None])
        # Normalize rounding error before exposing probabilities as JSON.
        mass = battle[0].double()
        yield {
            "case": case["case"],
            "through": depth,
            "gain": gain.item(),
            "move": plan["moves"][int(gain.item() > MIN_GAIN)],
            "reply": (mass / mass.sum(-1, keepdim=True)).tolist(),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "weights", "cases"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--through", type=int, choices=range(1, 9), nargs="+", default=[1, 2, 4]
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    actor = load_actor(args.base)
    net = ContrastValue()
    net.load_state_dict(load(args.weights))
    for entry in records(args.cases):
        for row in predict(actor, net.eval(), entry, args.through):
            print(json.dumps(row), flush=True)
