"""Retrospective forecast of contested camps by masked two-ply rollouts.

No action is taken by the live policy here. The entry point never reads a
recorded reply, opponent opening or score. The evaluator can join on key later.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.camp_reply import event_key
from junqi.search.matched import armies
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.fit_intent import event
from scripts.intent_rows import contexts

SEEDS = (87139, 87143)


def setup(root):
    global sampler, policy
    torch.set_num_threads(1)
    sampler = load_actor(root / "086.pt")
    policy = load_actor(root / "061.pt")


def observations(folder):
    tasks = contexts(folder, "valid")
    for (key, v, old, stage, j), prior in zip(
        tasks, records(folder / "valid-camp.jsonl"), strict=True
    ):
        if key != prior["key"]:
            raise ValueError("response index mismatch")
        if prior["plan"][0] and prior["plan"][2]:
            yield key, v, old, stage, j


def predict(v, old, stage, j):
    if any(x < 0 and x not in (-12, -13) for x in v.board):
        raise ValueError("unmasked position")
    cache = {}
    result = []
    for seed in SEEDS:
        for board in armies(sampler.search, v, seed=seed):
            sim = Simulation(board, v.history)
            if sim.decision() != v:
                raise ValueError("inconsistent opening")
            sim.move(stage)
            for side in (1, 0):
                if sim.game.is_terminal():
                    break
                if sim.game.current_player() != side:
                    raise ValueError("wrong side")
                u = sim.decision()
                if any(x < 0 and x not in (-12, -13) for x in u.board):
                    raise ValueError("unmasked rollout")
                if u not in cache:
                    cache[u] = choose(policy, u)
                sim.move(cache[u])
            seq = sim.prefix
            if len(seq) < 2:
                raise ValueError("expected a non-terminal approach")
            z = event(v, stage, j, seq)
            phase = 0 if z == 0 else 1 if z == 2 else 2 if seq[2][1:3] == old else 3
            result.append((event_key(seq[1]), phase))
    return result


def one(job):
    key, *args = job
    return {"key": key, "forecasts": predict(*args)}


def run(root, folder, output, workers, verify):
    if verify:
        saved = records(output)
    else:
        output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for i, row in enumerate(pool.map(one, observations(folder)), 1):
            if verify:
                if next(saved) != json.loads(json.dumps(row)):
                    raise ValueError("different predictions")
            else:
                append(output, [row])
            print(i, row["key"], flush=True)
    if verify and next(saved, None) is not None:
        raise ValueError("unused forecasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
