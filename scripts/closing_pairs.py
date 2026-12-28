"""Check 038 on four-way paired games, including its actual follow-ups."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import closing_lines

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.search.encircle import eligible
from junqi.search.rescue import Defence
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.closing_replay import inspect, validate
from scripts.exchange_pairs import check
from scripts.rescue_replay import screened


def verify(record, stats):
    side = record["players"].index("new")
    mem = Memory(private_setup(record["initial"], side), side, record["first"])
    for t, event in enumerate(record["events"]):
        if event[0] == side:
            view = mem.decision()
            move = rotate(event[1:3], side)
            proof = Defence(view)
            if screened(view, move, stats, proof):
                raise ValueError(f"avoidable forcing loss on ply {t + 1}")
            if eligible(view):
                stats["eligible"] += 1
                depth, moves = closing_lines(view.board, proof.masks, view.quiet, 3)
                if depth:
                    stats[f"win_{depth}"] += 1
                    if (
                        move not in moves
                        or record["result"][0] != side
                        or len(record["events"]) - t > 2 * depth - 1
                    ):
                        raise ValueError(f"missed closing line on ply {t + 1}")
        mem.push(event)


def audit(folder, actor, base, seen):
    report = check(folder, actor, base, seen)
    stats = Counter()
    for path in sorted(folder.glob("*.jsonl")):
        group = list(records(path))
        for index, rec in enumerate(group, start=1):
            if rec["game"] != index:
                raise ValueError("expected sequential games within a batch")
            verify(rec, stats)
        for info in report["changes"]:
            if info["file"] != path.name:
                continue
            # In each quartet, swap colours at fixed initiative. These
            # games agree up to the first divergence, but may differ later.
            index = info["game"] - 1
            rec, other = group[index], group[index ^ 2]
            ply = info["ply"] - 1
            v = decision(rec, ply)
            proposal = inspect(actor, v, info["old"])
            if not proposal or proposal[0] != info["move"]:
                raise ValueError("divergence outside the closing policy")
            info.update(
                depth=proposal[1],
                samples=proposal[2],
                plies=len(rec["events"]) - ply,
                before=len(other["events"]) - ply,
            )
    report["screen"] = stats
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    validate(args.model, args.base)
    candidate, base = load_actor(args.model), load_actor(args.base)
    seen = set()
    for folder in args.folders:
        print(json.dumps(audit(folder, candidate, base, seen)), flush=True)
