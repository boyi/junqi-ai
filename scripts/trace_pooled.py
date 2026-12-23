"""Replay both stages under alternative orders of exactly the same 16 boards."""

import argparse
import json
from pathlib import Path

import torch

from junqi.search.balanced import sample
from junqi.search.defences import evaluate
from junqi.search.relay import propose
from junqi.training.branches import decision
from scripts.check_draws import choose
from scripts.trace_balanced import before_defence, defence_inputs
from scripts.verify_containment import load_pair, read_run


def stages(model, v, inputs, boards):
    """Recompute proposals and confirmations, allowing proposed moves to vary."""
    original, prior, e, rows, moves = inputs
    args = model.search.defences, model.search.value, v, prior
    rest = e, rows, moves, boards, sample, model.search.pooled
    solo = evaluate(*args, original, *rest)
    interim = solo["moves"][1] if solo and solo["accept"] else original
    relay = propose(*args, interim, *rest)
    final = relay["moves"][1] if relay and relay["accept"] else interim
    return dict(solo=solo, interim=interim, relay=relay, final=final)


@torch.no_grad()
def trace(root, base, candidate, v):
    inputs = defence_inputs(root, v)
    original, _, e, rows, _ = inputs
    boards = list(sample(v, e, rows))
    old, new = [], []
    for i in range(0, 16, 4):
        ordered = boards[i:] + boards[:i]
        old.append(stages(base, v, inputs, ordered))
        new.append(stages(candidate, v, inputs, ordered))
    if any(report != new[0] for report in new[1:]):
        raise ValueError("order-dependent pooled evaluation")
    actions = [old[0]["final"], new[0]["final"]]
    if actions != [choose(m, v) for m in (base, candidate)]:
        raise ValueError("trace disagrees with the deployed decision path")
    return dict(
        root=original, moves=actions, old=old[0], new=new[0],
        rotated=[r["final"] for r in old],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("candidate", "base", "summary"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--reference", action="store_true", help="use 022 versus 021 prefixes")
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "pooled")
    root = before_defence(old)
    folder = None
    for row in json.loads(args.summary.read_text())["changes"]:
        if folder != row["folder"]:
            folder = row["folder"]
            games, _ = read_run(Path(folder), "b")
        k = row["ply"] - 1
        game = games[row["game"] - 1]
        v = decision(game, k)
        info = trace(root, old, new, v)
        recorded = list(map(tuple, row["moves"]))
        if args.reference:
            if info["moves"][0] != recorded[1]:
                raise ValueError("reference 022 decision mismatch")
        elif info["moves"] != recorded:
            raise ValueError("unexpected moves")
        print(json.dumps(dict(folder=folder, game=row["game"], ply=k + 1, **info)), flush=True)
