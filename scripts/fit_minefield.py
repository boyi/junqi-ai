"""Fit formation frequencies on fresh train-only armies, excluding mirrors of test boards."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from junqi.envs.game import bucket, deal
from junqi.search.minefield import COVER


def fit(n=4096, seed=4026):
    if not n or n < 1:
        raise ValueError("expected positive sample size")
    rng = Random(seed)
    counts = Counter()
    types = Counter(COVER)
    for i in range(n):
        # One unrestricted army per fortified one. Swap colours equally.
        layout = ("random", ("fortress", "screen", "reserve")[i % 3])[
            :: 1 - 2 * (i % 2)
        ]
        b = deal(rng, "train", *layout)
        for half in (b[30:], [-r for r in b[:30][::-1]]):
            if bucket(half) >= 8:
                raise ValueError("not a training army")
            f = half.index(12)
            counts[sum(half[j] == 11 for j in (f - 1, f + 1, f - 5))] += 1
    # Exchangeable assignments at a fixed overlap. One pseudocount per
    # layout keeps non-standard formations possible even with sparse data.
    weights = [(1 + counts[t] / types[t]) / (2 * n + len(COVER)) for t in range(4)]
    return {
        "seed": seed,
        "armies": 2 * n,
        "counts": [counts[t] for t in range(4)],
        "weights": weights,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(fit(), indent=2) + "\n")
