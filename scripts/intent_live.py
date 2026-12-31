"""Replay the fitted first-alarm policies without forcing a saved decision."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

import torch

from scripts import intent_value as value

ev = value.ev


class Timed(value.gain.Once):
    def __init__(self, model):
        super().__init__(model)
        self.cost = None

    def propose(self, actor, v, old):
        start = process_time()
        before = self.used
        plan = super().propose(actor, v, old)
        if not before and self.used:
            self.cost = (len(v.history), round(1000 * (process_time() - start), 2))
        return plan


@torch.no_grad()
def compare(job):
    (group, i, version, r), expected, model, accept = job
    runs = []
    for seat in (0, 1):
        policy = Timed(model)
        p = ev.pe.Player(ev.pe.controller(version), "wide", strategy=policy)
        h, score = ev.arena.play(p, r["board"], r["first"], seat)
        if (
            not policy.cost
            or policy.cost[0] != expected["at"]
            or bool(p.change) != accept
            or h != value.report.verify.path(r, expected if accept else None)
            or score != (expected["score"] if accept else r["score"])
        ):
            raise ValueError("deployed choice disagrees with paired comparison")
        runs.append((p.change, p.follow, h, score))
    if runs[0] != runs[1]:
        raise ValueError("different physical seats")
    return group, i, model.behavior, accept, score, policy.cost[1]


def jobs(runs, source, data):
    for job, row in ev.report.games(runs, source):
        g, i, *_ = job
        if g != "135" and (g != "132" or i not in (5, 47, 71)):
            continue
        branch = row["trials"].get("wide")
        if branch:
            for name, d in data["models"].items():
                x = data["new" if g == "135" else "history"][name]
                accept = x["predictions"][f"{g}/{i}"] > 0
                yield job, branch, value.gain.Value(**d), accept


def run(runs, source, fit, workers):
    ev.arena.search.setup()
    data = json.loads(fit.read_text())
    with ProcessPoolExecutor(workers, initializer=ev.arena.search.setup) as pool:
        for row in pool.map(compare, jobs(runs, source, data)):
            print(*row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    ev.pe.ev.inputs(p)
    for name in ("source", "fit"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
