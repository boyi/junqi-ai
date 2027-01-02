"""Re-discover commitments from the original games, without trial outcomes."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import private_setup
from scripts import encircle_audit, encircle_scan, encircle_trial


def verify(game):
    h = game["events"]
    hit = encircle_scan.first_plan(private_setup(game["board"], 0), game["first"], h)
    if not hit:
        return
    k, proof = hit
    armies, replies, used, lines = encircle_audit.verify(
        proof.root, tuple(h[k][1:3]), proof
    )
    return {
        "key": [game[key] for key in ("group", "game", "side", "first")],
        "armies": armies,
        "responses": replies,
        "used": used,
        "lines": [[n, reason, count] for (n, reason), count in lines.items()],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=encircle_trial.BATCHES)
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    totals = Counter()
    with a.output.open("x") as out, ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(
            verify, encircle_trial.roles(a.paths, a.split), chunksize=8
        ):
            if row:
                print(json.dumps(row), file=out, flush=True)
                totals["proofs"] += 1
                totals["assignments"] += row["armies"]
                for _, reason, count in row["lines"]:
                    totals[reason] += count
    print(dict(totals))
