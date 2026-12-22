"""Generate legal training games on the train split using frozen policy play."""

import argparse
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import deal
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append


def generate(policy, out, games, seed):
    if games <= 0 or out.exists():
        raise ValueError("use a positive count and a new output file")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    actor = load_actor(policy)
    # Include the opening used by the server on both sides. The training
    # labels are never taken from a human match or an evaluation split.
    for offset in range(0, games, 64):
        tables = []
        for i in range(offset, min(offset + 64, games)):
            layouts = rng.choices(
                ["random", "screen", "advanced", "fortress", "center", "flank"],
                weights=[30, 40, 10, 10, 5, 5],
                k=2,
            )
            tables.append(Table(i + 1, deal(rng, "train", *layouts), i % 2, ("a", "b")))
        play(tables, {"a": actor, "b": actor}, rng, sample=(offset // 64) % 4 == 3)
        append(out, (t.record() for t in tables))
        if (offset + len(tables)) % 512 == 0:
            print("games", offset + len(tables), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=8192)
    p.add_argument("--seed", type=int, default=501)
    generate(**vars(p.parse_args()))
