"""Conditional continuations from two motivating public positions, never a test set."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.search import column, paired_reserve
from scripts.branch_audit import unchanged
from scripts.column_eval import ev


@torch.no_grad()
def branches(job):
    row, sample = job
    base = ev.web.player
    own, f, prefix = [0] * 30 + row["own"], row["first"], row["events"]
    v = reconstruct(own, 0, f, prefix)
    b = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=15603)[
        sample
    ]
    list(unchanged(v, b, f, prefix))
    results = []
    for agent in (base, column.Player(base)):
        line, score = ev.arena.play(agent, b, f, 0, prefix=prefix)
        if (line, score) != ev.arena.play(
            agent, b, f, 1, prefix=prefix
        ) or score != ev.arena.result(b, f, line):
            raise ValueError("changed line or terminal score")
        results.append((line[len(prefix)][1:3], score))
    if results[0][0] != row["old"] or results[0][0] == results[1][0]:
        raise ValueError("wrong fork")
    return len(prefix) + 1, sample, results


def run(workers):
    rows = json.loads(Path("tests/column_views.json").read_text())
    jobs = [(row, i) for row in rows for i in range(12)]
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for event in pool.map(branches, jobs):
            print(json.dumps(event), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
