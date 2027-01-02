"""Change only the assignment weights, keeping the public pairs and RNG streams fixed."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from random import Random
from zlib import crc32

import torch

from junqi.models.engagement import posterior
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import roll209, table209
from scripts.fresh198 import games, player


@torch.no_grad()
def armies(search, v):
    ev = Evidence(v.history, stable_sampling=True)
    probabilities = posterior(search, v, ev, search.distribution(ev, v.history))
    sampler = Sampler(ev, probabilities.tolist())
    rng = Random(crc32(str((v.board, v.history)).encode(), 209))
    for _ in range(4):
        army = opening(v)
        for token, rank in sampler.draw(rng).items():
            army[token] = -rank
        if Simulation(army, v.history).decision() != v:
            raise ValueError("different masked input")
        yield army


@torch.no_grad()
def batch(rows):
    actor = player().actor
    sims = []
    for r in rows:
        pair = roll209.unpack(r)
        for army in armies(actor.search, pair.view):
            for m in (pair.hit, pair.quiet):
                s = Simulation(army, pair.view.history)
                s.move(m)
                sims.append(s)
    finish(actor, sims)
    return [
        r | {"paths": [roll209.result(s) for s in sims[8 * k : 8 * (k + 1)]]}
        for k, r in enumerate(rows)
    ]


def batches(path):
    stream = table209.read(path)
    while chunk := list(islice(stream, 16)):
        yield chunk


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    total = 0
    with (
        a.out.open("x") as stream,
        ProcessPoolExecutor(a.workers, initializer=games.ev.web.setup) as pool,
    ):
        for data in pool.map(batch, batches(a.rows)):
            for row in data:
                print(json.dumps(row, separators=(",", ":")), file=stream)
                total += 1
            if total % 256 == 0:
                stream.flush()
                print(total, flush=True)
    print(total)
