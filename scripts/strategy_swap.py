"""Post-hoc paired intervention. Use the final cohort only, never for selection."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts.evolve import load, unpack
from scripts.evolve_eval import match
from scripts.scale_eval import metrics


def counterpart(path):
    arm, name = path.split("/")
    return ("rl" if arm == "evo" else "evo") + "/" + name


@torch.no_grad()
def block(job):
    root, row = job
    torch.set_num_threads(1)
    players = {}
    for name, path in (("evo", row["left"]), ("rl", row["right"])):
        actor, _, _ = unpack(load(root / path)["state"])
        actor.prior.copy_(load(root / counterpart(path))["state"]["actor"]["prior"])
        players[name] = actor
    h = row["formations"]
    games = match(h["evo"], h["rl"], ("evo", "rl"), players)
    return [0.5 if g["result"][0] == 2 else int(g["result"][0] == 0) for g in games]


def run(root, final, workers):
    if not json.loads((root / "config.json").read_text()).get("strategy"):
        raise ValueError("paired strategy lineages required")
    rows = json.loads((final / "last/blocks.json").read_text())
    with ProcessPoolExecutor(workers) as pool:
        scores = [v for batch in pool.map(block, [(root, r) for r in rows]) for v in batch]
    original = [v for r in rows for v in r["scores"]["direct"]]
    diff = [a - b for a, b in zip(scores, original, strict=True)]
    print(json.dumps(dict(swapped=metrics(scores, 430999), delta=metrics(diff, 430999))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("final", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
