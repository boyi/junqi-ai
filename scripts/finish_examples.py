"""Generate only certified positive sets from private self-play prefixes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi._engine import forced_lines

from junqi.envs.game import Memory, bucket, private_setup, replay
from junqi.search.evidence import Evidence
from junqi.search.sampling import opening, supported
from junqi.training.storage import append, records


def label(v):
    if -12 not in v.board or len(v.actions) < 2 or min(j for _, j in v.actions) >= 15:
        return
    if any(v.board[j] == -12 for _, j in v.actions):
        return
    masks = [0] * 60
    for cell, rs in supported(Evidence(v.history)).items():
        masks[cell] = sum(1 << r for r in rs)
    depth, good = forced_lines(v.board, masks, v.quiet, 4)
    if depth >= 2 and len(good) < len(v.actions):
        return {
            "own": opening(v)[30:],
            "events": [[p, i, j, k, x, y] for p, i, j, k, _, x, y in v.history],
            "depth": depth,
            "good": good,
        }


def extract(job):
    g, split = job
    board = g["initial"]
    if split not in ("train", "valid") or any(
        bucket(h) not in (range(8) if split == "train" else (8,))
        for h in (board[30:], [-x for x in board[:30][::-1]])
    ):
        raise ValueError("incorrect self-play split")
    if g["players"] not in (["fast", "fast"], ["control", "control"]):
        raise ValueError("expected self-play")
    replay(g)
    mem = [Memory(private_setup(board, p), p, g["first"]) for p in (0, 1)]
    out = []
    for e in g["events"]:
        u = mem[e[0]]
        if -12 in u.board and sum(x < 0 for x in u.board) <= 12:
            row = label(u.decision())
            if row:
                out.append(row)
        for m in mem:
            m.push(e)
    return out


def run(files, split, out, workers, limit):
    out.touch(exist_ok=False)
    counts = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for file in files:
            jobs = (
                (r, split)
                for i, r in enumerate(records(file))
                if not limit or i < limit
            )
            for k, group in enumerate(pool.map(extract, jobs, chunksize=16), 1):
                if group:
                    append(out, group)
                    counts.update(z["depth"] for z in group)
                if k % 512 == 0:
                    print(k, counts, flush=True)
            print(file.name, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "valid"))
    p.add_argument("out", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    run(**vars(p.parse_args()))
