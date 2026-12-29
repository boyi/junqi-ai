"""Swap both initiative and seats for two frozen models against the 061 parent."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.mine_choice import MineSearch
from junqi.search.mine_risk import engineers
from junqi.training.storage import append
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.fit_mine import train
from scripts.habit_audit import score
from scripts.mine_decisions import opportunities
from scripts.search_arena import identical
from scripts.search_labels import replay_line


def candidate(base, shield, weights):
    data = load(base)
    if "mine_risk081" in data:
        raise ValueError("expected unmodified parent")
    data["mine_risk081"] = {
        "shield": load(shield),
        "weights": weights,
        "threshold": 0.30,
    }
    MineSearch(data)
    return data


def models(train_rows, active, joint):
    weights, _ = train(train_rows, "played")
    return [(active, weights), (joint, None)]


def build(base, shield, train_rows, active, joint):
    for output, weights in models(train_rows, active, joint):
        with output.open("xb") as f:
            torch.save(candidate(base, shield, weights), f)


def setup(base, shield, train_rows, active, joint):
    global actors
    torch.set_num_threads(1)
    for path, weights in models(train_rows, active, joint):
        if not identical(load(path), candidate(base, shield, weights)):
            raise ValueError("unexpected change to parent model")
    actors = {
        "old": load_actor(base),
        "active": load_actor(active),
        "joint": load_actor(joint),
    }


def forks(r):
    # A policy uses the reference prefix only up to its first divergence in that seat.
    visited = set()
    for t, side, v, old, _, _, cells, _, use in opportunities(r):
        if use not in cells or not engineers(v, use):
            continue
        if choose(actors["old"], v) != old:
            raise ValueError(f"061 control diverged at ply {t + 1}")
        for mode in ("active", "joint"):
            key = mode, side
            if key in visited:
                continue
            new = choose(actors[mode], v)
            if new != old:
                if new not in engineers(v, use):
                    raise ValueError("unexpected substitution")
                visited.add(key)
                yield mode, side, t, v, new


def group(row):
    results = {key: [] for key in ("active", "joint")}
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
    for name in ("base", "shield", "train_rows", "active", "joint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    paths = (args.base, args.shield, args.train_rows, args.active, args.joint)
    if args.build:
        build(*paths)
    if args.source and args.output:
        run(paths, args.source, args.output, args.workers)
    elif args.source or args.output or not args.build:
        parser.error("supply both --source and --output or --build")
