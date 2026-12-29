"""Swap both initiative and seats for two frozen models against the 061 parent."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.search.preference import select
from junqi.search.swing import offers
from junqi.search.tree import Search
from junqi.training.branches import decision
from junqi.training.storage import append
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.paired_endings import prefixes
from scripts.search_arena import identical
from scripts.search_labels import replay_line


def candidate(base, weights):
    data = load(base)
    if "preference080" in data:
        raise ValueError("expected 061 parent")
    data["preference080"] = load(weights)
    Search(data)
    return data


def models(weights, rank, repeat):
    return [(rank, weights / "rank.pt"), (repeat, weights / "repeat.pt")]


def build(base, weights, rank, repeat):
    for output, state in models(weights, rank, repeat):
        with output.open("xb") as f:
            torch.save(candidate(base, state), f)


def setup(base, weights, rank, repeat):
    global actors
    torch.set_num_threads(1)
    for path, state in models(weights, rank, repeat):
        if not identical(load(path), candidate(base, state)):
            raise ValueError("unexpected change to parent model")
    actors = {
        "old": load_actor(base),
        "rank": load_actor(rank),
        "repeat": load_actor(repeat),
    }


def forks(r):
    """Only the final comparison differs. Recompute its inputs on the masked view.

    Each policy plays a separate game in each seat. Once its first move
    differs, never use another reference event for that game's decisions.
    """
    visited = set()
    for t in prefixes(r):
        event = r["events"][t]
        side = event[0]
        v = decision(r, t)
        if not any(v.board[j] < 0 for _, j in v.actions):
            continue
        prior = neural_prior(actors["old"], v)
        if not offers(v, prior):
            continue
        old = choose(actors["old"], v)
        if rotate(old, side) != tuple(event[1:3]):
            raise ValueError(f"061 control diverged at ply {t + 1}")
        for mode in ("rank", "repeat"):
            key = mode, side
            if key in visited:
                continue
            new = select(actors[mode].search, v, old, prior)
            if new != old:
                if choose(actors[mode], v) != new:
                    raise ValueError("direct comparison and full search disagree")
                visited.add(key)
                yield mode, side, t, v, new


def group(row):
    results = {key: [] for key in ("rank", "repeat")}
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
    for name in ("base", "weights", "rank", "repeat"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    paths = (args.base, args.weights, args.rank, args.repeat)
    if args.build:
        build(*paths)
    if args.source and args.output:
        run(paths, args.source, args.output, args.workers)
    elif args.source or args.output or not args.build:
        parser.error("supply both --source and --output or --build")
