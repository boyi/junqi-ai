"""Build nonterminal value examples, keeping both seats of a layout together."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup
from junqi.models.after_value import encode
from scripts.crossed_pairs import identity
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score


def observations(job):
    group, row = job
    examples = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        for t, event in enumerate(r["events"][:-1]):
            for m in mem:
                m.push(event)
            p = event[0]
            m = mem[p]
            b = m.board[::-1] if p else m.board
            if sum(x < 0 for x in b) > 10:
                continue
            features = encode(b, m.history, m.quiet)
            examples.append([group, f, p, t, int(2 * score(r, p)), *features])
    return np.asarray(examples, dtype=np.float32)


def grouped(paths):
    seen = set()
    n = 0
    for path in paths:
        for row in inputs(path):
            board = row["pair"][0]["initial"]
            for half in (board[30:], [-r for r in board[:30][::-1]]):
                key = identity(half)
                if key in seen:
                    raise ValueError("repeated or reflected half across sources")
                seen.add(key)
            yield n, row
            n += 1


def build(sources, output, workers):
    output.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        batch = []
        for n, data in enumerate(
            pool.map(observations, grouped(sources), chunksize=8), 1
        ):
            if len(data):
                batch.append(data)
            if n % 128 == 0:
                save(output, n, batch)
                batch = []
        if batch:
            save(output, n, batch)


def save(output, n, batch):
    arr = np.concatenate(batch)
    np.save(output / f"{n:05}.npy", arr, allow_pickle=False)
    print(n, len(arr), arr.shape[1] - 5, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    build(**vars(p.parse_args()))
