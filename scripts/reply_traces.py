"""Collect three masked search actions on each branch of sampled flag entries."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch

from junqi.envs.game import bucket
from junqi.models.contrast import SAMPLES, worlds
from junqi.models.policy import load_actor
from junqi.search.commitment import proposal
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.sampling_replay import observe


def setup(base):
    global teacher
    torch.set_num_threads(1)
    teacher = load_actor(base)
    s = teacher.search
    if (
        s.engagement is None
        or s.commitment is not None
        or s.recheck_entry
        or s.contrast is not None
    ):
        raise ValueError("expected frozen 061")


@torch.no_grad()
def trace(item):
    case, count, valid = item
    if set(case) != {"key", "view", "moves"} or not 1 <= count <= SAMPLES:
        raise ValueError("invalid masked case or sample count")
    v = observe(case["view"])
    if bucket(case["view"]["own"]) not in ([8] if valid else range(8)):
        raise ValueError("wrong dataset split")
    plan = proposal(teacher, v, choose(teacher, v))
    if (
        not plan
        or plan["x"][0] >= 0.8
        or list(map(list, plan["moves"])) != case["moves"]
    ):
        raise ValueError("entry pair differs from the frozen decision")

    @lru_cache(maxsize=256)
    def action(view):
        return choose(teacher, view)

    draws = []
    for index, (source, board) in enumerate(worlds(teacher.search, v)):
        if index % SAMPLES >= count:
            continue
        lines = []
        for move in plan["moves"]:
            sim = Simulation(board, v.history)
            if sim.decision() != v:
                raise ValueError("sample changed the private observation")
            sim.move(move)
            for _ in range(3):
                if sim.game.is_terminal():
                    break
                sim.move(action(sim.decision()))
            lines.append(sim.prefix)
        draws.append({"source": source, "army": board[:30], "lines": lines})
    if len(draws) != 2 * count:
        raise ValueError("incomplete draws")
    return {**case, "draws": draws}


def collect(base, cases, out, valid, count, workers):
    with (
        out.open("x") as f,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(base,)) as pool,
    ):
        jobs = ((r, count, valid) for r in records(cases))
        for n, r in enumerate(pool.map(trace, jobs), 1):
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            if n % 8 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "cases", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--valid", action="store_true")
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    collect(**vars(p.parse_args()))
