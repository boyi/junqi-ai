"""Evaluate two challengers against the same recorded third policy on matched seats."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import torch

from junqi.duel import paired_ci
from scripts.verify_containment import divergence, load_pair, read_run, scores


def panel(points, seed):
    return dict(wdl=[points.count(x) for x in (1, 0.5, 0)],
                score=mean(points), ci95=paired_ci(points, seed))


def compare(candidate, base, opponent, runs, seed, switch="pooled"):
    new, old = load_pair(candidate, base, switch)
    points, reference, delta, changes = [], [], [], []
    boards, codes = set(), set()
    for new_dir, old_dir in runs:
        pairs = []
        for folder, checkpoint in ((new_dir, candidate), (old_dir, base)):
            config = json.loads((folder / "evaluation.json").read_text())
            if (Path(config["a"]).resolve(), Path(config["b"]).resolve()) != (
                checkpoint.resolve(), opponent.resolve()
            ):
                raise ValueError("wrong challenger or opponent")
            games, code = read_run(folder, "b")
            pairs.append(games)
            codes.add(code)
        for a, b in zip(*pairs, strict=True):
            if a["initial"] != b["initial"] or a["first"] != b["first"] or a["players"] != b["players"]:
                raise ValueError("unmatched positions or seats")
            if a["game"] % 2:
                board = tuple(a["initial"])
                if board in boards:
                    raise ValueError("repeated opening")
                boards.add(board)
            x, y = scores([a, b])
            points.append(x)
            reference.append(y)
            delta.append(x - y)
            if a["events"] != b["events"]:
                # A deterministic common opponent cannot diverge first.
                k = next(i for i, (u, v) in enumerate(zip(a["events"], b["events"])) if u != v)
                if a["events"][k][0] != a["players"].index("a"):
                    raise ValueError("opponent diverged first")
                row = divergence(a, b, new, old, switch)
                changes.append(dict(row, folder=str(new_dir), delta=x - y))
    if len(codes) != 1:
        raise ValueError("expected one engine version")
    return dict(
        code=codes.pop(), pairs=len(boards), candidate=panel(points, seed),
        base=panel(reference, seed), delta=mean(delta), ci95=paired_ci(delta, seed),
        by_delta=Counter(delta), changes=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("candidate", "base", "opponent"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--run", type=Path, nargs=2, action="append", required=True)
    p.add_argument("--seed", type=int, default=402222)
    p.add_argument("--switch", choices=("pooled", "forcing", "attack", "follow", "blockade"), default="pooled")
    args = p.parse_args()
    torch.set_num_threads(1)
    result = compare(args.candidate, args.base, args.opponent, args.run, args.seed, args.switch)
    print(json.dumps(result, indent=2))
