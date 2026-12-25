"""Replay 032 candidates using cross-fitted rank and joint setup predictions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random

import torch
from junqi.envs.game import bucket
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision, finish
from junqi.training.storage import records
from scripts.formation_belief import SLOTS, prepare
from scripts.scale_eval import read
from scripts.worlds import fit
from scripts.world_calibrate import calibrate


def restrict(choices, pattern):
    constrained = choices.copy()
    for k, (t, rank) in enumerate(SLOTS):
        constrained[t] = [(r, w) for r, w in choices[t] if (r == rank) == bool(pattern & (1 << k))]
        if not constrained[t]:
            return None
    return constrained


def draw(v, weights, shape, rng):
    own = opening(v)[30:]
    if bucket(own) >= 8:
        raise ValueError("invalid training position")
    sampler = Sampler(Evidence(v.history), weights)
    original = sampler.choices
    valid = {k: c for k in range(32) if (c := restrict(original, k)) is not None}
    seen = set()
    for _ in range(48):
        if not valid:
            break
        k = rng.choices(list(valid), weights=[max(shape[i], 1e-9) for i in valid])[0]
        sampler.choices = valid[k]
        try:
            enemy = sampler.draw(rng)
        except ValueError:
            del valid[k]
            continue
        half = [enemy.get(i, 0) for i in reversed(range(30))]
        if bucket(half) >= 8 or tuple(half) in seen:
            continue
        b = [-x for x in half[::-1]] + own
        try:
            sim = Simulation(b, v.history)
        except ValueError:
            continue
        if sim.game.is_terminal() or sim.decision() != v:
            continue
        seen.add(tuple(half))
        yield b


def init(base):
    global actor
    torch.set_num_threads(1)
    actor = read(base)[0]


@torch.no_grad()
def collect(batch):
    sims = []
    rows = []
    for row, rec, weights, shape in batch:
        v = decision(rec, row["ply"])
        real = row["boards"][0]
        boards = [real]
        for board in draw(v, weights, shape, Random(435100 + row["game"])):
            if board != real:
                boards.append(board)
            if len(boards) == 3:
                break
        fallback = len(boards) < 3
        if fallback:
            boards = row["boards"]
        for b in boards[1:]:
            for action in row["actions"]:
                sim = Simulation(b, v.history)
                sim.move(tuple(action))
                sims.append(sim)
        rows.append(dict(row, boards=boards, fallback=fallback))
    scores = iter(finish(actor, sims))
    for row in rows:
        row["scores"] = [row["scores"][0]] + [[next(scores), next(scores)] for _ in range(2)]
    return rows


def run(base, games, old, out, workers):
    prepare(base, games, old, out)
    predictions = torch.load(out / "predictions.pt", map_location="cpu", weights_only=True)
    data = list(records(games))

    def jobs():
        batch = []
        for i, row in enumerate(records(old / "rows.jsonl")):
            if row["game"] != predictions["ids"][i]:
                raise ValueError("source changed")
            rec = data[row["game"] - 1]
            batch.append(
                (row, rec, predictions["rank"][i].tolist(), predictions["shape"][i].tolist())
            )
            if len(batch) == 40:
                yield batch
                batch = []
        if batch:
            yield batch

    with ProcessPoolExecutor(workers, initializer=init, initargs=(base,)) as pool:
        with (out / "rows.jsonl").open("x") as f:
            for rows in pool.map(collect, jobs()):
                for r in rows:
                    print(json.dumps(r), file=f)
    fit(out)
    calibrate(out, out / "calibrated")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "games", "old", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
