"""Swap initiatives and seats against the frozen parent in each unseen army pair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.access_return import accept, advantage
from junqi.models.policy import load_actor
from junqi.search.support import SupportSearch, comparison
from junqi.training.storage import append
from scripts.access_rows import planned
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.search_arena import identical
from scripts.search_labels import replay_line


def candidate(base, shield, forecast, weights):
    data = load(base)
    if "support082" in data:
        raise ValueError("expected 061")
    data["support082"] = {
        "shield": load(shield),
        "forecast": load(forecast),
        "gain": load(weights) if weights else None,
    }
    SupportSearch(data)
    return data


def setup(base, shield, forecast, weights, path):
    global actors
    torch.set_num_threads(1)
    if not identical(load(path), candidate(base, shield, forecast, weights)):
        raise ValueError("mismatched candidate")
    actors = load_actor(base), load_actor(path)


def changes(r, old_actor, new_actor):
    """A seat can reuse the 061 line up to, but not after, its first change."""
    visited = set()
    search = new_actor.search
    for t, p, v, old, prepared in planned(r):
        if p in visited or not prepared[-1]:
            continue
        result = comparison(
            search.layout_net,
            search.forecasts,
            v,
            old,
            neural_prior(old_actor, v),
            prepared,
        )
        if result is None:
            continue
        j, m, prob, features = result
        if not accept(search.gain, prob, features):
            continue
        if choose(old_actor, v) != old or choose(new_actor, v) != m:
            raise ValueError("masked action mismatch")
        visited.add(p)
        yield (
            t,
            p,
            v,
            m,
            j,
            prob,
            None if search.gain is None else advantage(search.gain, features),
        )
        if len(visited) == 2:
            break


def group(row):
    old, new = actors
    results = []
    for f, r in enumerate(row["pair"]):
        for t, p, v, m, j, probs, gain in changes(r, old, new):
            b = r["initial"] if not p else [-z for z in reversed(r["initial"])]
            line = finish(b, v, m, new, old)
            replay_line(b, v, m, line)
            results.append(
                {
                    "first": f,
                    "side": p,
                    "t": t,
                    "move": m,
                    "target": j,
                    "prob": probs,
                    "gain": gain,
                    "line": line,
                    "base": score(r, p),
                }
            )
    return {"key": row["key"], "changes": results}


def run(paths, source, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=paths) as pool:
        for n, z in enumerate(pool.map(group, inputs(source)), 1):
            append(output, [z])
            if n % 16 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("base", "shield", "forecast", "path"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    files = args.base, args.shield, args.forecast, args.weights
    if args.build:
        model = candidate(*files)
        with args.path.open("xb") as f:
            torch.save(model, f)
    if args.source and args.output:
        run((*files, args.path), args.source, args.output, args.workers)
    elif args.source or args.output or not args.build:
        parser.error("supply --build or both --source and --output")
