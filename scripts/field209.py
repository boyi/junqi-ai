"""Freeze 191 controls before checking interventions on disjoint openings."""

import argparse
from pathlib import Path

from scripts import field208, fresh202, fresh204, fresh205
from scripts.fresh198 import fresh192, games

SEED = 4501209


def validate(root):
    tasks = fresh202.schedule(SEED)
    blocks = {x for _, b, _ in tasks for x in fresh192.check.layout(b)}
    for seed in (*field208.PREVIOUS, field208.SEED):
        for _, b, _ in fresh202.openings(seed):
            if blocks & fresh192.check.layout(b):
                raise ValueError("previous evaluation layout")
    fresh204.validate(tasks, root)
    return tasks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    tasks = validate(a.archive)
    games.write(a.out, a.workers, fresh205.run, tasks)
    print(len(list(field208.perspectives(a.out, tasks))), "verified seats")
