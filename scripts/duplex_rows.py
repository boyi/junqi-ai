"""Supervise a two-seat critic from completed baseline self-play only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.position_value import WIDTH, features
from scripts.after_rows import grouped
from scripts.habit_audit import score


def observation(mem):
    board = mem.board[::-1] if mem.side else mem.board
    return features(board, mem.history, mem.quiet)


def contacts(job):
    n, row = job
    rows = []
    for f, r in enumerate(row["pair"]):
        replay(r)
        if f != r["first"]:
            raise ValueError("wrong initiative")
        seats = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        ev = r["events"]
        pending = None
        pairs = []
        for t, e in enumerate(ev):
            p, i, j, k, *_ = e
            attack = (
                t
                and t + 2 < len(ev)
                and ev[t - 1][2:4] == [j, 0]
                and k
                and 2 <= seats[p].board[i] <= 9
            )
            for mem in seats:
                mem.push(e)
            if pending is not None:
                pairs.append((t - 1, 1 - p, pending, observation(seats[p])))
            pending = observation(seats[p]) if attack else None
        for t, p, a, b in pairs:
            # No window labels, actual actions or ranks from the future enter a or b.
            losses = [
                sum(
                    7 <= own <= 9 and k in (3, 1 if away else 2)
                    for away, _, _, k, own, *_ in seats[q].history[t + 2 : t + 18]
                )
                for q in (p, 1 - p)
            ]
            rows.append([n, f, p, t, score(r, p), *losses, *a, *b])
    return rows


def run(sources, output, workers):
    if output.exists():
        raise FileExistsError(output)
    rows = []
    count = 0
    with ProcessPoolExecutor(workers) as pool:
        for count, part in enumerate(
            pool.map(contacts, grouped(sources), chunksize=8), 1
        ):
            rows.extend(part)
            if count % 512 == 0:
                print(count, len(rows), flush=True)
    array = np.asarray(rows, np.float32)
    if not rows or array.shape[1] != 2 * WIDTH + 7:
        raise ValueError("empty or invalid rows")
    with output.open("xb") as f:
        np.savez_compressed(f, rows=array, groups=count)
    print(count, array.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
