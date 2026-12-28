"""Find the first 038 change from a frozen 037 game and continue both branches."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.encircle import change, eligible
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.rescue_replay import finish, verify_suffix
from scripts.safe_replay import invariant


def validate(model, base):
    # The fast scan can skip positions only if nothing outside the closing
    # stage differs from the policy that produced the archived decisions.
    new, old = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (model, base)
    ]
    if new.pop("closing038", None) not in ("attempt", "proof", "compare") or (
        new.pop("kind") != old.pop("kind")
    ):
        raise ValueError("expected 038 candidate and 037 baseline")
    try:
        torch.testing.assert_close(new, old, rtol=0, atol=0)
    except (AssertionError, TypeError) as err:
        raise ValueError("different underlying policies") from err


def init(model, base, opponent):
    global candidate, baseline, other
    torch.set_num_threads(1)
    candidate, baseline, other = map(load_actor, (model, base, opponent))


def inspect(candidate, view, old):
    if not eligible(view):
        return
    ev = Evidence(view.history)
    guard = Guard(view, ev)
    rows = candidate.search.distribution(ev, view.history).tolist()
    return change(view, old, guard, ev, rows, mode=candidate.search.closing)


def batch(path):
    counts = Counter()
    cases = []
    rng = Random(46138)
    for rec in records(path):
        replay(rec)
        counts["games"] += 1
        side = rec["players"].index("new")
        mem = Memory(private_setup(rec["initial"], side), side, rec["first"])
        for t, event in enumerate(rec["events"]):
            if event[0] == side:
                view = mem.decision()
                old = rotate(event[1:3], side)
                report = inspect(candidate, view, old)
                if report:
                    move, depth, counts_by_batch = report
                    weights = invariant(candidate, view, rng)
                    if move != view.actions[
                        weights.index(max(weights))
                    ] or old != choose(baseline, view):
                        raise ValueError("could not reproduce fork")
                    verify_suffix(rec, t, baseline, other)
                    # Only the referee receives the recorded enemy setup.
                    board = rec["initial"]
                    if side:
                        board = [-x for x in board[::-1]]
                    result = finish(board, view, move, candidate, other, depth or 3)
                    if depth and (
                        result["score"] != 1 or result["plies"] > 2 * depth - 1
                    ):
                        raise ValueError("failed to finish certified win")
                    w = rec["result"][0]
                    cases.append(
                        {
                            "folder": path.parent.name,
                            "file": path.name,
                            "game": rec["game"],
                            "ply": t + 1,
                            "old": old,
                            "move": move,
                            "depth": depth,
                            "counts": counts_by_batch,
                            "quiet": view.quiet,
                            "earlier": 0.5 if w == 2 else int(w == side),
                            "left": len(rec["events"]) - t,
                            "new": result,
                        }
                    )
                    break
            mem.push(event)
    return counts, cases


def run(model, base, opponent, folders, workers):
    validate(model, base)
    files = [p for f in folders for p in sorted(f.glob("*.jsonl"))]
    if not files:
        raise ValueError("no games")
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(model, base, opponent)
    ) as pool:
        results = list(pool.map(batch, files))
    return {
        "games": sum(stats["games"] for stats, _ in results),
        "cases": [c for _, group in results for c in group],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "base", "opponent"):
        p.add_argument(name, type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    print(json.dumps(run(**vars(p.parse_args()))))
