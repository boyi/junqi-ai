"""Replay both continuations of each swap divergence under a frozen 058S."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi.models.policy import load_actor
from scripts.opportunity_replay import audit as replay
from scripts.pursuit_pairs import DUELS, proposals
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def inspect(v, models):
    rng = Random(59014 + len(v.history))
    dist = {k: invariant(a, v, rng) for k, a in models.items()}
    chosen = {k: best(v, s) for k, s in dist.items()}
    expected, info = proposals(
        models["base"], models["roll"].search.pursuit, v, dist["base"]
    )
    if not info or expected != chosen or len(set(chosen.values())) != 2:
        raise ValueError("inconsistent pursuit proposal")
    return chosen, info


def audit(path, models, cache):
    return replay(path, models, cache, duels=DUELS, inspector=inspect, control="base")


def load(base, roll, rush):
    torch.set_num_threads(1)
    return {
        k: load_actor(p) for k, p in {"base": base, "roll": roll, "rush": rush}.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "roll", "rush", "folder"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    models = load(a.base, a.roll, a.rush)
    cache = {}
    for path in sorted(a.folder.glob("*/*/*.jsonl")):
        print(json.dumps(audit(path, models, cache)), flush=True)
