"""Quantify how often the sampled policy could try a non-bomb action."""

from collections import Counter
from pathlib import Path
import sys

import torch

from junqi.agents.inference import probabilities
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.scale_eval import read


def inspect(base, games):
    actor, _, _ = read(base)
    torch.set_num_threads(1)
    counts = Counter()
    for rec in records(games):
        for ply, event in enumerate(rec["events"][:20]):
            if event[0]:
                continue
            v = decision(rec, ply)
            i, j = event[1:3]
            if v.board[i] != 10 or v.board[j] >= 0:
                continue
            p = probabilities(actor, v)
            if v.actions[p.index(max(p))] != (i, j):
                raise ValueError("unexpected policy")
            other = [w for w, (src, _) in zip(p, v.actions, strict=True) if v.board[src] != 10]
            counts["attacks"] += 1
            counts["legal"] += bool(other)
            counts["positive"] += sum(other) > 0
            counts["below_5pct"] += sum(other) < 0.05
            counts["above_25pct"] += sum(other) >= 0.25
            counts["mass"] += sum(other)
    return counts


if __name__ == "__main__":
    print(inspect(*map(Path, sys.argv[1:])))
