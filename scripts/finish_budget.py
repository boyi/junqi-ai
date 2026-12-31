"""Count proofs in the same validation positions at identical node budgets."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import finish_line

from junqi.envs.game import bucket, reconstruct
from junqi.models import finisher
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from junqi.training.storage import records
from scripts.finish_examples import label


def benchmark(net, rows):
    seen = set()
    stats = Counter()
    for r in rows:
        if bucket(r["own"]) != 8:
            raise ValueError("expected validation split")
        v = reconstruct([0] * 30 + r["own"], 0, r["events"][0][0], r["events"])
        if v in seen:
            continue
        seen.add(v)
        proof = label(v)
        if (
            not proof
            or proof["depth"] != r["depth"]
            or proof["good"] != list(map(tuple, r["good"]))
        ):
            raise ValueError("incorrect witness")
        known = supported(Evidence(v.history))
        masks = [0] * 60
        for i, rs in known.items():
            masks[i] = sum(1 << r for r in rs)
        order = finisher.order(net, v, known)
        for budget in (32, 128, 512, 2000, 4000):
            found = tuple(
                finish_line(v.board, masks, v.quiet, 4, o, budget)[0] is not None
                for o in ([], order)
            )
            stats[(budget, *found)] += 1
    if not seen:
        raise ValueError("empty validation set")
    print("budget both fixed_only learned_only neither")
    for k in sorted({z[0] for z in stats}):
        print(
            k,
            stats[k, True, True],
            stats[k, True, False],
            stats[k, False, True],
            stats[k, False, False],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("rows", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    benchmark(finisher.load(args.model), records(args.rows))
