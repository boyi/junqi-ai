"""Audit 037 colour swaps, public views and actual exchanges after play."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import bucket, replay, rotate
from junqi.models.policy import load_actor
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.exchange_replay import analyse, exchanges
from scripts.safe_replay import invariant


def change(left, right, actor, base, rng):
    if left["events"] == right["events"]:
        return None
    t = next(
        i for i, (a, b) in enumerate(zip(left["events"], right["events"])) if a != b
    )
    side = left["events"][t][0]
    new, old = (left, right) if left["players"][side] == "new" else (right, left)
    info = analyse(actor, base, new, t, rng)
    if decision(new, t) != decision(old, t) or any(
        rotate(rec["events"][t][1:3], side) != info[key]
        for rec, key in [(new, "move"), (old, "old")]
    ):
        raise ValueError("could not reproduce first divergence")

    def score(rec):
        return 0.5 if rec["result"][0] == 2 else int(rec["result"][0] == side)

    return dict(delta=score(new) - score(old), **info)


def check(folder, actor, base, seen):
    counts = {"new": Counter(), "old": Counter()}
    changes = []
    rng = Random(4537)
    for path in sorted(folder.glob("*.jsonl")):
        rows = list(records(path))
        if len(rows) != 32:
            raise ValueError("incomplete batch")
        for start in range(0, 32, 4):
            group = rows[start : start + 4]
            board = group[0]["initial"]
            if (
                tuple(board) in seen
                or min(bucket(board[30:]), bucket([-x for x in board[:30][::-1]])) != 9
            ):
                raise ValueError("duplicate or non-test board")
            seen.add(tuple(board))
            for k, r in enumerate(group):
                replay(r)
                side, first = divmod(k, 2)
                if (
                    r["initial"] != board
                    or r["players"] != ["new", "old"][:: 1 - 2 * side]
                    or r["first"] != first
                ):
                    raise ValueError("not a paired opening")
                for who, name in enumerate(r["players"]):
                    exchanges(r, who, counts[name])
                    w = r["result"][0]
                    counts[name][
                        "draw" if w == 2 else "win" if w == who else "loss"
                    ] += 1
                times = [t for t, e in enumerate(r["events"]) if e[0] == side]
                t = times[len(times) // 2]
                v = decision(r, t)
                dist = invariant(actor, v, rng)
                if v.actions[dist.index(max(dist))] != rotate(
                    r["events"][t][1:3], side
                ):
                    raise ValueError("midgame move changed")
                counts["new"]["invariant"] += 1
            for first in (0, 1):
                event = change(group[first], group[first + 2], actor, base, rng)
                if event:
                    changes.append(dict(file=path.name, **event))
    if not counts["new"]["invariant"]:
        raise ValueError("no paired games")
    return {"folder": folder.name, "counts": counts, "changes": changes}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    candidate, base = load_actor(args.model), load_actor(args.base)
    seen = set()
    for folder in args.folders:
        print(json.dumps(check(folder, candidate, base, seen)), flush=True)
