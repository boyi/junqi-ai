"""Pair a frozen 061 vs 061 reference with both deadline policies, in both seats."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import bucket, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.tree import Search
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.crossed_pairs import identity
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.search_arena import identical
from scripts.search_labels import replay_line


def candidate(base, weights, *, prior_only=False):
    data = load(base)
    if "conversion078" in data or "conversion_prior078" in data:
        raise ValueError("expected 061 parent")
    data["conversion078"] = load(weights)
    if prior_only:
        data["conversion_prior078"] = True
    Search(data)
    return data


def build(base, weights, full, prior):
    for path, flag in [(full, False), (prior, True)]:
        with path.open("xb") as f:
            torch.save(candidate(base, weights, prior_only=flag), f)


def setup(base, weights, full, prior):
    global actors
    torch.set_num_threads(1)
    for path, flag in [(full, False), (prior, True)]:
        if not identical(load(path), candidate(base, weights, prior_only=flag)):
            raise ValueError("unexpected change to parent model")
    actors = {
        "old": load_actor(base),
        "full": load_actor(full),
        "prior": load_actor(prior),
    }


def inputs(path):
    seen = set()
    for row in records(path):
        pair = row["pair"]
        if len(pair) != 2:
            raise ValueError("expected a pair of initiative swaps")
        board = pair[0]["initial"]
        for half in (board[30:], [-r for r in board[:30][::-1]]):
            key = identity(half)
            if key in seen or bucket(half) != 9:
                raise ValueError("repeated, reflected or non-test army")
            seen.add(key)
        for first, r in enumerate(pair):
            if (
                r["initial"] != board
                or r["first"] != first
                or r["players"] != ["base", "base"]
            ):
                raise ValueError("expected matching 061 controls")
            replay(r)
        yield row


def forks(r):
    """Replay the shared reference until each side's first divergence.

    No inference input contains the actual enemy formation, future events, or
    even the reference move. Never use a reference move after a divergence.
    """
    quiet = 0
    visited = set()
    for t, event in enumerate(r["events"]):
        side = event[0]
        if quiet >= 68:
            v = decision(r, t)
            old = choose(actors["old"], v)
            if v.quiet != quiet or rotate(old, side) != tuple(event[1:3]):
                raise ValueError(f"061 control diverged at ply {t + 1}")
            for mode in ("full", "prior"):
                key = mode, side
                if key not in visited:
                    new = choose(actors[mode], v)
                    if new != old:
                        visited.add(key)
                        yield mode, side, t, v, new
        quiet = 0 if event[3] else quiet + 1


def group(row):
    results = {key: [] for key in ("full", "prior")}
    for first, r in enumerate(row["pair"]):
        for mode, side, t, v, m in forks(r):
            b = r["initial"] if side == 0 else [-x for x in r["initial"][::-1]]
            line = finish(b, v, m, actors[mode], actors["old"])
            replay_line(b, v, m, line)
            results[mode].append(
                {
                    "first": first,
                    "side": side,
                    "t": t,
                    "move": m,
                    "line": line,
                    "base": score(r, side),
                }
            )
    return dict(key=row["key"], **results)


def run(paths, source, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=paths) as pool:
        for n, row in enumerate(pool.map(group, inputs(source)), 1):
            append(output, [row])
            if n % 16 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "weights", "full", "prior"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    paths = (args.base, args.weights, args.full, args.prior)
    if args.build:
        build(*paths)
    if args.source and args.output:
        run(paths, args.source, args.output, args.workers)
    elif args.source or args.output or not args.build:
        parser.error("supply both --source and --output or --build")
