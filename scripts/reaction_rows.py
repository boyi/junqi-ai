"""Only append the observed label after constructing all plausible replies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.reaction import WIDTH, encode
from scripts.deadline_pairs import inputs


def events(r):
    memories = [Memory(private_setup(r["initial"], p), p, r["first"]) for p in (0, 1)]
    for t, event in enumerate(r["events"][:91]):
        p = event[0]
        for m in memories:
            m.push(event)
        mem = memories[p]
        if t + 1 == len(r["events"]) or mem.quiet > 12 or event[3] not in (0, 1):
            continue
        board = mem.board[::-1] if p else mem.board
        actions, x = encode(board, mem.history, mem.quiet)
        reply = r["events"][t + 1]
        if p == reply[0]:
            raise ValueError("expected a reply")
        label = actions.index(rotate(reply[1:3], p))
        yield t, x, label, event[3]


def rows(job):
    index, row = job
    meta = []
    xx = []
    for first, r in enumerate(row["pair"]):
        for t, x, y, result in events(r):
            meta.append((index, first, t, len(x), y, result))
            xx.extend(x)
    return np.asarray(meta, dtype=np.int32).reshape(-1, 6), np.asarray(
        xx, dtype=np.float32
    ).reshape(-1, WIDTH)


def digest(data):
    for name, val in data.items():
        print(name, list(val.shape), sha256(val.numpy().tobytes()).hexdigest())


def collect(source, output, workers):
    if output.exists():
        raise ValueError("existing feature file")
    pieces = []
    with ProcessPoolExecutor(workers) as pool:
        for i, item in enumerate(
            pool.map(rows, enumerate(inputs(source)), chunksize=4), 1
        ):
            pieces.append(item)
            if i % 64 == 0:
                print(i, flush=True)
    meta, x = [
        torch.from_numpy(np.concatenate(part)) for part in zip(*pieces, strict=True)
    ]
    data = {"meta": meta, "x": x}
    digest(data)
    with output.open("xb") as f:
        torch.save(data, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    collect(**vars(p.parse_args()))
