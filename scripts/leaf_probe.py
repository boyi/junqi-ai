"""Compare frozen critics on the same masked observations and hypothetical armies."""

import argparse
import json
from pathlib import Path

import torch

from junqi.models.leaf import GLOBAL, features
from junqi.models.policy import load_actor
from junqi.search.balanced import sample
from junqi.search.evidence import Evidence
from junqi.training.storage import records
from scripts.sampling_replay import freeze, observe


@torch.no_grad()
def predict(v, search, static):
    """No initial board, actual reply or game result is available here."""
    ev = Evidence(v.history, stable_sampling=True)
    rows = search.distribution(ev, v.history).tolist()
    boards = list(sample(v, ev, rows, tag="leaf-eval", count=16))
    x = torch.tensor(
        [features(b, 0, v.quiet, v.history) for b in boards], dtype=torch.float32
    )
    root = search.value(torch.tensor([b + [1] for b in boards]))
    old = search.outcome(x[:, :, :GLOBAL])
    new, risk = search.leaf(x)
    twin, _ = static(x)
    logits = torch.stack([root, old, new, (new + old) * 0.5, (twin + old) * 0.5])
    return logits.sigmoid().mean(1).tolist(), risk[:, 0].sigmoid().mean(0).tolist()


def label(r, t):
    side = r["events"][t][0]
    winner = r["result"][0]
    return 0.5 if winner == 2 else int(winner == side)


def evaluate(paths, model, control, seed):
    search = load_actor(model).search
    static = load_actor(control).search.leaf
    if search.leaf is None or static is None:
        raise ValueError("expected two 051 critics")
    games = (r for path in paths for r in records(path))
    for row, rec in zip(freeze(paths, seed), games, strict=True):
        v = observe(row)
        means, risks = predict(v, search, static)
        yield {
            "ply": len(v.history),
            "means": means,
            "risks": risks,
            "score": label(rec, len(v.history)),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=62341)
    args = p.parse_args()
    torch.set_num_threads(1)
    for x in evaluate(args.paths, args.model, args.control, args.seed):
        print(json.dumps(x))
