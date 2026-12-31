"""Offline attribution on a player's view. Never infer a saving label from delay."""

import argparse
import json
from pathlib import Path

from junqi._engine import approach_losses

from junqi.search import approach
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.approach_pressure import starts


def deadlines(v, masks):
    """Keep shorter proofs. A longer bounded search can miss the same line."""
    remaining = list(v.actions)
    proved = {}
    for depth in (4, 5):
        verdicts = approach_losses(v.board, masks, v.quiet, remaining, depth, 50_000)
        for a, loses in zip(remaining, verdicts, strict=True):
            if loses:
                proved[a] = depth
        remaining = [a for a in remaining if a not in proved]
    return proved


def classify(v, old, move):
    """Separate unconditional and conditional losses from unproved cases.

    All moves are assessed at the same root. No actual hidden rank, chosen
    reply or final result enters this classification.
    """
    check(v)
    if (
        old not in v.actions
        or move not in v.actions
        or old == move
        or not approach.eligible(v, old)
    ):
        raise ValueError("invalid proposed contrast")
    d = Defence(v)
    danger = approach.risk(v, d, old)
    if not danger or not approach.held(v, d.masks, move, 4):
        raise ValueError("missing four-turn contrast")
    public = deadlines(v, d.masks)
    c = v.history[-1][2]
    masks = d.masks.copy()
    masks[c] = sum(1 << r for r in danger)
    # The loss proof with the wider masks remains valid in the subset.
    subset = public.copy()
    for a, k in deadlines(v, masks).items():
        subset[a] = min(k, subset.get(a, k))
    if move in public and public[move] <= 4 or move in subset and subset[move] <= 4:
        raise ArithmeticError("conflicting loss and hold")
    if len(public) == len(v.actions):
        state = "forced"
    elif len(subset) == len(v.actions):
        state = "forced_if_threat"
    elif approach.held(v, d.masks, move, 5):
        if move in subset:
            raise ArithmeticError("conflicting five-turn certificates")
        state = "holds_five"
    else:
        state = "unresolved"
    return {
        "status": state,
        "legal": len(v.actions),
        "public_losses": len(public),
        "conditional_losses": len(subset),
        "old_public": public.get(old),
        "new_public": public.get(move),
        "new_conditional": subset.get(move),
        "threat": danger,
    }


def run(tempo, parent, trial, paths):
    for (n, row), t, c, r in zip(
        grouped(paths), records(tempo), records(parent), records(trial), strict=True
    ):
        if any(z["n"] != n or z["key"] != row["key"] for z in (t, c, r)):
            raise ValueError("wrong layout")
        if r["games"]:
            for v, step in starts(row, t, c, r):
                stats = classify(v, tuple(step["old"]), tuple(step["move"]))
                print(
                    json.dumps({"layout": n + 1, "ply": step["t"] + 1, **stats}),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("tempo", "parent", "trial"):
        parser.add_argument(name, type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    run(**vars(parser.parse_args()))
