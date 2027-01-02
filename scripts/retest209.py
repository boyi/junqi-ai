"""Retrospective replication on 206. No pooling with the prospectively reserved boards."""

import argparse
import json
from pathlib import Path

from scripts import duel209, effect209, field208, fresh202, fresh206, veto209
from scripts.fresh198 import games

if __name__ == "__main__":
    t = argparse.ArgumentParser()
    t.add_argument("control", type=Path)
    t.add_argument("network", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--workers", type=int, default=4)
    args = t.parse_args()
    src = list(field208.perspectives(args.control, fresh202.openings(fresh206.SEED)))
    games.write(
        args.out, args.workers, duel209.run, [(job, args.network) for job in src]
    )
    nets = duel209.weights(args.network)
    print(json.dumps(effect209.report(src, args.out, nets), sort_keys=True), flush=True)
    print(json.dumps(veto209.report(src, args.out, nets), sort_keys=True))
