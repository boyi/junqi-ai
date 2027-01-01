"""Replay each sampled branch in the opposite seat and verify the critic inputs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from junqi.envs.game import reconstruct
from junqi.models import quiet_outcome as value
from junqi.search import outlast
from junqi.search import quiet_value as search
from scripts import paired_reserve_draws as audit

ev = audit.ev


def mirror(f, h, q):
    def verify(step, b, arm, events, leaves):
        alt = audit.Branch(b, f, h, q.move if arm else q.old, 1)
        extra = q.extra
        check = []
        for ply in range(1, search.DEPTH + 1):
            if alt.live():
                m, extra = step(alt.decision(), ply, search.DEPTH, bool(arm), extra)
                alt.step(m)
            if ply % 2 == 0:
                if alt.live():
                    u = alt.memory[1]
                    check.append(value.vector(u.board[::-1], tuple(u.history), u.quiet))
                else:
                    check.append(alt.result()[1])
        if tuple(map(tuple, alt.line)) != events or tuple(check) != leaves:
            raise ValueError("seat changed leaf")

    return verify


def setup(folder):
    global models
    ev.web.setup()
    models = {str(i): value.restore(folder / f"{i}.pt") for i in (3, 4)}


@torch.no_grad()
def score(job):
    item, seed, cold = job
    key, own, f, h, old = item
    base = ev.web.player
    actor, nets = base.actor, base.base.nets
    v = reconstruct(own, 0, f, h)
    q = outlast.propose(actor, v, old)
    if not q:
        raise ValueError("missing proposal")
    boards = search.paired.sample(actor, nets, v, seed=seed)
    for b in (boards[0], boards[-1]):
        for args in audit.unchanged(v, b, f, h):
            u = reconstruct(*args)
            if (
                outlast.propose(actor, u, old) != q
                or search.paired.sample(actor, nets, u, seed=seed) != boards
            ):
                raise ValueError("different proposal or worlds")
    start = perf_counter()
    tree = search.explore(actor, nets, v, q, seed, mirror(f, h, q))
    results = {k: search.probabilities(ms, tree) for k, ms in models.items()}
    ms = round(1000 * (perf_counter() - start), 1)
    if cold and tree != search.explore(actor, nets, v, q, seed, backwards=True):
        raise ValueError("cache or order changed result")
    return {
        "group": key[0],
        "game": key[1],
        "at": len(h),
        "offer": asdict(q),
        "seed": seed,
        "ms": ms,
        "pred": results,
    }


def run(source, pairs, folder, output, workers, seed, cold, part):
    from scripts.outcome_games import GROUPS

    items = (
        (item, seed, cold)
        for item in audit.forks(source, pairs)
        if item[0][0] in GROUPS[part]
    )
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(folder,)) as pool,
    ):
        n = 0
        for n, row in enumerate(pool.map(score, items), 1):
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            if n % 10 == 0:
                print(n, flush=True)
    if not n:
        raise ValueError("no forks")
    print("done", n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "pairs", "folder", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=search.SEED)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--part", choices=("train", "history", "fresh"), default="history")
    run(**vars(p.parse_args()))
