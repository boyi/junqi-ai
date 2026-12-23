"""Additional frozen-policy training games with a displaced guard mine."""

import argparse
from pathlib import Path
from random import Random

import torch

from junqi._engine import formation
from junqi.envs.game import arrange, bucket
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append


def opening(rng):
    while True:
        half = formation(rng.getrandbits(64), 0)[30:]
        arrange(half, rng.choice(("screen", "advanced", "fortress")), rng)
        i = rng.choice([x for x in range(20, 30) if half[x] == 11])
        j = rng.choice([x for x in range(20, 30) if x not in (26, 28) and half[x] <= 10])
        half[i], half[j] = half[j], half[i]
        if bucket(half) < 8:
            return half


def generate(out, games=2048, seed=1401):
    if games <= 0 or out.exists():
        raise ValueError("positive count and a new output file required")
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    actor = load_actor(Path(__file__).resolve().parents[1] / "web/informed.pt")
    for start in range(0, games, 64):
        tables = []
        for i in range(start, min(start + 64, games)):
            b = [-x for x in reversed(opening(rng))] + opening(rng)
            tables.append(Table(i + 1, b, i % 2, ("a", "b")))
        play(tables, {"a": actor, "b": actor}, rng, sample=(start // 64) % 4 == 3)
        append(out, (t.record() for t in tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=2048)
    generate(**vars(parser.parse_args()))
