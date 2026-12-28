"""Evaluate all fixed diagnostic pairs under full search, before seeing 045's gate."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import distill_teacher
from scripts.rescue_replay import finish


def evaluate(job):
    game, row = job
    # Independently reproduce the candidates and teacher prefix before scoring.
    previous = distill_teacher.annotate(job)
    if previous["board"] != row["board"]:
        raise ValueError("different position")
    v, board = distill_teacher.prefix(game, row)
    full = distill_teacher.search
    actual = [
        finish(board, v, tuple(m), full, full, 1)["score"] for m in row["actions"]
    ]
    return dict(previous, full=actual)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "expert", "data", "samples"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    pairs = list(distill_teacher.games(a.data, a.samples))
    with ProcessPoolExecutor(
        a.workers, initializer=distill_teacher.init, initargs=(a.root, a.expert)
    ) as pool:
        for row in pool.map(evaluate, pairs[len(pairs) // 2 :]):
            print(json.dumps(row), flush=True)
