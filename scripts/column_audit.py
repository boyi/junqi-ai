"""Replay each changed defence with opponent ranks independently reassigned."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import column, paired_reserve
from scripts import column_eval as trial
from scripts.branch_audit import unchanged

ev = trial.ev


@torch.no_grad()
def verify(item):
    g, r = item
    base = ev.web.player
    own = private_setup(g["board"], 0)
    f, h = g["first"], g["events"]
    counts = Counter(games=1)
    if (r["group"], r["game"], r["base"]) != (g["group"], g["game"], g["score"]):
        raise ValueError("wrong control")
    for x in r["forks"]:
        if x.get("blocked"):
            continue
        agent = column.Player(base, x["modes"][0])
        line = h[: x["at"]] + x["suffix"]
        if ev.arena.result(g["board"], f, line) != x["score"]:
            raise ValueError("wrong score")
        state = column.Pending()
        for t, old, m, depth in x["steps"]:
            prefix = line[:t]
            if line[t][:3] != [0, *m] or (t != x["at"] and state.plan is None):
                raise ValueError("invalid plan trace")
            ref, post = agent.step(own, 0, f, prefix, state)
            if ref != tuple(m) or (post.plan.remaining if post.plan else None) != depth:
                raise ValueError("different original move or continuation")
            if old != m:
                v = reconstruct(own, 0, f, prefix)
                armies = paired_reserve.sample(
                    base.actor, base.base.nets, v, count=12, seed=15602
                )
                if len(armies) != 12:
                    raise ValueError("incomplete replacement")
                counts["first" if t == x["at"] else "follow"] += 1
                counts["distinct"] += len(set(map(tuple, armies)))
                for i, b in enumerate(armies):
                    for args in unchanged(v, b, f, prefix):
                        counts["views"] += 1
                        # Identical full decision inputs on all draws. Run the
                        # policy again in each seat on the first replacement.
                        if i == 0:
                            raw, z = agent.step(*args, state)
                            if (rotate(raw, args[1]), z) != (ref, post):
                                raise ValueError("changed action or plan")
                            counts["recomputed"] += 1
            state = post
    return counts


def run(path, paths, workers, fresh):
    total = Counter()
    with (
        path.open() as rows,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        pairs = zip(trial.data.source(paths, fresh), map(json.loads, rows), strict=True)
        for r in pool.map(verify, pairs, chunksize=8):
            total.update(r)
    print(total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
