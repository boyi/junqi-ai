"""Paired returns from independent choices at a common training prefix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import replay
from junqi.models.policy import load_actor
from junqi.search.advantage import CHECK, features, shortlist
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.tree import Simulation
from junqi.training.branches import decision, finish
from junqi.training.storage import append, records
from scripts.probe_train import training


def init(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)
    if (
        not actor.search.extend
        or actor.search.probe
        or actor.search.mobility
        or getattr(actor.search, "advantage", None)
    ):
        raise ValueError("expected 039 with the three-turn defence only")


@torch.no_grad()
def candidate(rec, ply, check):
    if not training(rec["initial"]):
        raise ValueError("expected a training layout")
    replay(rec)
    if ply >= len(rec["events"]):
        return None
    v = decision(rec, ply)
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    if guard.danger or guard.forced or v.quiet >= 24:
        return None
    dist = probabilities(actor, v)
    actions = shortlist(v, guard, dist)
    if not actions:
        return None
    pred = actor.search.distribution(ev, v.history).tolist()
    row = {
        "game": rec["game"],
        "ply": ply + 1,
        "actions": actions,
        "x": features(actor, v, ev, pred, dist, actions),
    }
    if check:
        row["check"] = features(actor, v, ev, pred, dist, actions, CHECK)
    if row["x"] is None or (check and row["check"] is None):
        return None
    board = rec["initial"]
    rotated = [-x for x in reversed(board)]
    key = min(board, rotated)
    row["board"] = sha256(bytes(x + 12 for x in key)).hexdigest()
    if rec["events"][ply][0]:
        board = rotated
    sims = []
    for m in actions:
        s = Simulation(board, v.history)
        if s.decision() != v:
            raise ValueError("inconsistent public prefix")
        s.move(m)
        sims.append(s)
    return row, sims


def batch(job):
    start, records_, check = job
    rows, branches = [], []
    for i, r in enumerate(records_):
        pair = candidate(r, Random(start + i).randrange(48), check)
        if pair:
            row, sims = pair
            rows.append(row)
            branches.extend(sims)
    outcomes = finish(actor, branches)
    for i, row in enumerate(rows):
        row["scores"] = outcomes[2 * i : 2 * i + 2]
    return rows


def run(model, games, out, limit, seed, check, workers):
    if limit < 1 or out.exists():
        raise ValueError("expected a fresh output and positive limit")
    data = list(records(games))[:limit]
    if not data:
        raise ValueError("no games")
    jobs = [(seed + i, data[i : i + 32], check) for i in range(0, len(data), 32)]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model,)) as pool:
        count = 0
        for i, rows in enumerate(pool.map(batch, jobs), 1):
            append(out, rows)
            count += len(rows)
            if i % 8 == 0 or i == len(jobs):
                print(i, len(jobs), count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "games", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--limit", type=int, default=8192)
    p.add_argument("--seed", type=int, default=54401)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
