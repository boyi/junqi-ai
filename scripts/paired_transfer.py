"""On paired duels, change just the first differing move and freeze both continuations."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import torch

from junqi.training.branches import decision
from junqi.web.service import BUNDLED
from junqi.models.policy import load_actor
from scripts.compare_moves import finish
from scripts.verify_containment import divergence, load_pair, read_run


@torch.no_grad()
def compare(folder, candidate, base, fast, limit):
    games, code = read_run(folder, "b")
    rows = []
    for x, y in zip(games[::2], games[1::2], strict=True):
        if x["events"] == y["events"]:
            continue
        info = divergence(x, y, candidate, base, "paired")
        k = info["ply"] - 1
        v = decision(x, k)
        side = x["events"][k][0]
        # Only the simulator receives the recorded army, after both actions
        # were reproduced from the masked view. No future moves are replayed.
        board = x["initial"]
        if side:
            board = [-r for r in board[::-1]]
        for label, actor in (("fast", fast), ("search", base)):
            info[label] = [finish(board, v, m, (actor, actor)) for m in info["moves"]]
        rows.append(info)
        if len(rows) == limit:
            break
    return dict(folder=str(folder), code=code, rows=rows)


def summary(runs):
    seen = set()
    rows = []
    for run in runs:
        if run["folder"] in seen or run["code"] != runs[0]["code"]:
            raise ValueError("duplicate folder or mixed versions")
        seen.add(run["folder"])
        rows.extend(run["rows"])
    if not rows:
        raise ValueError("no differing moves")
    result = dict(n=len(rows))
    for key in ("fast", "search"):
        delta = [r[key][1] - r[key][0] for r in rows]
        result[key] = dict(by_delta=dict(Counter(delta)), mean=mean(delta))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--limit", type=int, default=2, help="first differing pairs per folder")
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    if args.limit < 1:
        p.error("expected positive limit")
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "paired")
    fast = load_actor(BUNDLED["TACTIC-004"])
    runs = [compare(f, new, old, fast, args.limit) for f in args.folders]
    print(json.dumps(dict(summary=summary(runs), runs=runs)))
