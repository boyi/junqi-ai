"""Audit swapped games and screen 039's actual decisions for forcing losses."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.training.storage import records
from scripts.counter_replay import hits
from scripts.exchange_pairs import check
from scripts.rescue_replay import screened


def audit(folder, actor, base, seen):
    report = check(folder, actor, base, seen)
    stats, cases = Counter(), []
    losses = {"new": Counter(), "old": Counter()}
    for path in sorted(folder.glob("*.jsonl")):
        for rec in records(path):
            for side, name in enumerate(rec["players"]):
                hits(rec, side, losses[name])
            side = rec["players"].index("new")
            mem = Memory(private_setup(rec["initial"], side), side, rec["first"])
            for t, e in enumerate(rec["events"]):
                if e[0] == side:
                    v = mem.decision()
                    m = rotate(e[1:3], side)
                    danger = screened(v, m, stats)
                    if danger:
                        depth, alternatives = danger
                        cases.append(
                            {
                                "file": path.name,
                                "game": rec["game"],
                                "ply": t + 1,
                                "move": m,
                                "depth": depth,
                                "alternatives": sorted(alternatives),
                            }
                        )
                mem.push(e)
    report.update(screen=stats, cases=cases, losses=losses)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    actor, base = load_actor(args.model), load_actor(args.base)
    seen = set()
    for folder in args.folders:
        print(json.dumps(audit(folder, actor, base, seen)), flush=True)
