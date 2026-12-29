"""Freeze paired proposals on player views, then attach referee labels offline."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import replay
from junqi.models.commitment import alternative, features
from junqi.models.policy import load_actor
from junqi.search.pursuit import continue_games
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.posterior_examples import chunks
from scripts.pursuit_examples import positions


def setup(model):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(model)


def event(line):
    """First battle loss, exchange, removed on reply, or survives."""
    first, *reply = line
    if first[3] in (2, 3):
        return first[3] - 2
    if reply and reply[0][2] == first[2] and reply[0][3] in (1, 3):
        return 2
    return 3


def propose(v, options):
    prior = neural_prior(actor, v)
    m = max(options, key=lambda a: prior[v.actions.index(a)])
    wait = alternative(v, m, prior)
    if wait is not None:
        return [m, wait], features(actor, v, m, wait, prior)


def collect(row):
    replay(row)
    done = set()
    for t, p, v, options in positions(row):
        if p in done:
            continue
        choice = propose(v, options)
        if not choice:
            continue
        done.add(p)
        moves, x = choice
        b = row["initial"]
        if p:
            b = [-z for z in b[::-1]]
        sims = []
        for m in moves:
            sim = Simulation(b, v.history)
            if sim.decision() != v:
                raise ValueError("wrong player view")
            sim.move(m)
            sims.append(sim)
        yield {"game": row["game"], "t": t, "p": p, "ms": moves, "x": x}, sims


@torch.no_grad()
def batch(rows):
    pairs = [pair for row in rows for pair in collect(row)]
    sims = [s for _, branch in pairs for s in branch]
    for move in range(2, 4):
        continue_games(actor.search.replies, sims)
    live = [s for s in sims if not s.game.is_terminal()]
    while live:
        continue_games(actor, live)
        live = [s for s in live if not s.game.is_terminal()]
    for sample, branch in pairs:
        sample["outcome"] = event(branch[0].prefix)
        sample["scores"] = [(1 + s.game.get_rewards()[0]) / 2 for s in branch]
    return [sample for sample, _ in pairs]


def run(model, folders, out, workers, count):
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(model,)) as pool:
        for split, allowed in [("valid", [8]), ("train", range(8))]:

            def source(split, allowed):
                for root in folders:
                    for k, chunk in enumerate(
                        chunks(records(root / (split + ".jsonl")), allowed)
                    ):
                        if count and k >= count:
                            break
                        for row in chunk:
                            b = row["initial"]
                            key = min(tuple(b), tuple(-u for u in b[::-1]))
                            if key in seen:
                                raise ValueError("duplicate opening")
                            seen.add(key)
                        yield chunk

            n = 0
            with (out / (split + ".jsonl")).open("x") as stream:
                for i, rows in enumerate(pool.map(batch, source(split, allowed)), 1):
                    for r in rows:
                        print(json.dumps(r), file=stream)
                    n += len(rows)
                    if i % 10 == 0:
                        print(split, i, n, flush=True)
                print(split, "total", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--count", type=int, default=0)
    run(**vars(p.parse_args()))
