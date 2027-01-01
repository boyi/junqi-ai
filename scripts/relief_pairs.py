"""Select the first safe choice and play the other branch in both seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import relief
from scripts import branch_pairs as pairs
from scripts import rival_eval as trial

ev = trial.ev
POOLS = {**pairs.paired.POOLS, "reserve": (4502146, 8192)}


def find(own, first, h):
    mem = Memory(own, 0, first)
    rotated = Memory(own[::-1], 1, 1 - first)
    for t, e in enumerate(h):
        if e[0] == 0 and relief.guard.candidate(mem.board, mem.quiet, e[1:3]):
            v = mem.decision()
            if v != rotated.decision():
                raise ValueError("seat changed input")
            if q := relief.offer(ev.web.player.actor, trial.model, v, tuple(e[1:3])):
                return t, q
        mem.push(e)
        rotated.push(reverse(e))
    return None


@torch.no_grad()
def batch(jobs):
    rows, staged, branches = [], [], []
    for i, r in jobs:
        b, f, h = r["initial"], r["first"], r["events"]
        base = ev.arena.result(b, f, h)
        row = {"game": i, "base": base}
        rows.append(row)
        hit = find(private_setup(b, 0), f, h)
        if not hit:
            continue
        t, q = hit
        runs = pairs.schedule(b, f, h[:t], q.move)
        branches.extend(runs)
        row.update(at=t, offer=asdict(q))
        staged.append((row, b, f, h[:t], runs))
    if branches:
        pairs.paired.finish(ev.web.player.actor, branches)
    for row, b, f, prefix, runs in staged:
        line, y = pairs.verified(b, f, prefix, runs)
        row.update(suffix=line, score=y)
    return rows


def games(source, split):
    seed, count = POOLS[split]
    yield from pairs.paired.intent_plain.jobs(source, count, seed)


def blocks(source, split):
    stream = games(source, split)
    while x := list(islice(stream, 64)):
        yield x


def run(folder, source, output, split, workers):
    n = count = 0
    with (
        output.open("x") as f,
        ProcessPoolExecutor(
            workers, initializer=trial.setup, initargs=(folder,)
        ) as pool,
    ):
        for block in pool.map(batch, blocks(source, split)):
            for r in block:
                n += 1
                count += int("at" in r)
                print(json.dumps(r, separators=(",", ":")), file=f)
            f.flush()
            if n == 64 or n % 512 == 0:
                print(n, count, flush=True)
    if n != 2 * POOLS[split][1]:
        raise ValueError("missing games")
    print(n, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "source", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("split", choices=tuple(POOLS))
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
