"""Resample hidden armies once per position, sharing every draw across moves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.contrast import worlds
from junqi.models.policy import load_actor
from junqi.search.swing import offers
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.fit_swing import labels
from scripts.paired_endings import finish_batch, sources


def inputs(root, original, split):
    games = {(name, k): r for name, k, r in sources(root, split)}
    seen = set()
    for row in records(original / (split + ".jsonl")):
        key = tuple(row["key"])
        if key in seen or key[:2] not in games:
            raise ValueError("unknown or repeated training observation")
        seen.add(key)
        yield games[key[:2]], key, row["quiet"], list(map(tuple, row["actions"]))


def setup(model):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(model)


def masked(actor, job):
    r, key, q, actions = job
    v = decision(r, key[2])
    if v.quiet != q or offers(v, neural_prior(actor, v)) != actions:
        raise ValueError("unexpected observation or move list")
    draws = list(worlds(actor.search, v, tag="preference080", count=2))
    if [k for k, _ in draws] != [0, 0, 1, 1]:
        raise ValueError("expected two complete draws per rank model")
    return v, [b for _, b in draws]


def work(job):
    _, key, _, actions = job
    v, armies = masked(actor, job)
    sims = []
    for b in armies:
        for m in actions:
            sim = Simulation(b, v.history)
            if sim.decision() != v:
                raise ValueError("sampled army leaked into observation")
            sim.move(m)
            sims.append(sim)
    paths = finish_batch(actor, sims)
    n = len(actions)
    return {
        "key": key,
        "arms": [
            {"army": b, "lines": paths[i * n : i * n + n]} for i, b in enumerate(armies)
        ],
    }


def verify(actor, root, original, extra, split):
    jobs = inputs(root, original, split)
    rows = records(extra / (split + ".jsonl"))
    for job, row in zip(jobs, rows, strict=True):
        _, key, _, actions = job
        if tuple(row["key"]) != key:
            raise ValueError("unpaired training observation")
        v, armies = masked(actor, job)
        yield torch.stack(
            [
                labels(v, b, actions, arm)
                for b, arm in zip(armies, row["arms"], strict=True)
            ],
            dim=1,
        )


def run(model, root, original, extra, workers, check):
    if check:
        setup(model)
        for split in ("valid", "train"):
            y = torch.cat(list(verify(actor, root, original, extra, split)))
            print(split, y.shape, int((y[:, :, 1] != 0).sum()), flush=True)
        return
    extra.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(model,)) as pool:
        for split in ("valid", "train"):
            jobs = list(inputs(root, original, split))
            for i, row in enumerate(pool.map(work, jobs), 1):
                append(extra / (split + ".jsonl"), [row])
                if i % 100 == 0 or i == len(jobs):
                    print(split, i, len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "root", "original", "extra"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
