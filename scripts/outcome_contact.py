"""Repeat the exploratory contact policy with four seeds on identical public prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import reconstruct
from junqi.search import quiet_tempo as tempo
from scripts import outcome_seeds as audit

runner = audit.runner
report = audit.report


@torch.no_grad()
def choose(item):
    key, own, first, h, old = item
    v = reconstruct(own, 0, first, h)
    base = runner.ev.web.player
    q = runner.outlast.propose(base.actor, v, old)
    if not q:
        raise ValueError("missing alternative")
    checks = []
    for seed in audit.SEEDS:
        gate = tempo.Contact(base.base.nets, runner.models["3"], seed)
        checks.append(gate(base.actor, v, q))
    return key, len(h), checks


def run(group, source, pairs, labels, folder, workers):
    items = (r for r in runner.audit.forks(source, pairs) if r[0][0] == group)
    answers = [r for r in report.read(labels) if r["group"] == group and "at" in r]
    with ProcessPoolExecutor(
        workers, initializer=runner.setup, initargs=(folder,)
    ) as pool:
        selected = []
        delta = []
        for (key, t, checks), r in zip(pool.map(choose, items), answers, strict=True):
            if (key, t) != (report.group(r), r["at"]):
                raise ValueError("wrong game")
            selected.append(checks)
            delta.append(r["score"] - r["base"])
            print(key, checks, delta[-1], flush=True)
    if not selected:
        raise ValueError("no candidates")
    print(
        group,
        "flips",
        sum(len(set(x)) > 1 for x in selected),
        "used",
        np.sum(selected, axis=0),
        "points",
        np.asarray(delta) @ np.asarray(selected),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("150", "151"))
    for k in ("source", "pairs", "labels", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
