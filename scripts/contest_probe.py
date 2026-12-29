"""Estimate the value of a public move pair under alternate plausible armies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.conditional import armies, estimate, split
from junqi.search.evidence import Evidence
from junqi.search.habits import forecast
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision, finish
from junqi.training.storage import records
from scripts.conditional_replay import changes
from scripts.contest_replay import play_out


@torch.no_grad()
def batches(search, v, moves, repeats, seed):
    """Choose both proposals once, before any referee reconstruction."""
    ev = Evidence(v.history, stable_sampling=True)
    prob = forecast(search.formation, v, ev, search.habit)
    pred = search.distribution(ev, v.history).tolist()
    sampler = Sampler(ev, [[round(x, 4) for x in row] for row in pred])
    groups = list(split(prob, moves[0][1], seed))
    for group in groups:

        def draws(group=group):
            for i in range(repeats):
                current = next(
                    g for g in split(prob, moves[0][1], seed + i) if g.ids == group.ids
                )
                yield from armies(sampler, opening(v), current)

        yield group, draws()


def fast(actor, v, pair, boards):
    sims = []
    for b in boards:
        for m in pair:
            s = Simulation(b, v.history)
            if s.decision() != v:
                raise ValueError("incompatible sampled army")
            s.move(m)
            sims.append(s)
    scores = finish(actor, sims)
    return list(zip(scores[::2], scores[1::2], strict=True))


def init(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)


def strong(item):
    b, v, pair = item
    return [play_out(b, v, m, actor)["score"] for m in pair]


def analyse(model, v, pair, repeats, seed, pool):
    groups = []
    values = []
    detail = []
    for group, boards in batches(model.search, v, pair, repeats, seed):
        groups.append(group)
        if pool is None:
            outcomes = []
            while batch := list(islice(boards, 32)):
                outcomes.extend(fast(model, v, pair, batch))
        else:
            outcomes = list(pool.map(strong, ((b, v, pair) for b in boards)))
        # Both horizons coincide here. Each paired return goes to terminal.
        values.append([(0, b - a, b - a) for a, b in outcomes])
        detail.append({"mine": group.mine, "mass": group.mass, "scores": outcomes})
    band = []
    for odds in (0.5, 1.0, 2.0):
        point = estimate(groups, values, odds)
        band.append({"mine": point.mine, "gain": point.short, "se": point.error})
    return {"band": band, "groups": detail}


def run(args, pool):
    torch.set_num_threads(1)
    model = load_actor(args.control)
    for path in args.paths:
        rows = list(records(path))
        for x in changes(rows):
            v = decision(rows[x["game"] - 1], x["t"])
            result = analyse(model, v, x["ms"], args.repeats, args.seed, pool)
            print(
                json.dumps(
                    {
                        "group": path.parent.name,
                        "file": path.name,
                        "game": x["game"],
                        "t": x["t"],
                        **result,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=94812)
    p.add_argument("--search", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("expected at least one batch per stratum")
    if args.search:
        with ProcessPoolExecutor(
            args.workers, initializer=init, initargs=(args.control,)
        ) as pool:
            run(args, pool)
    else:
        run(args, None)
