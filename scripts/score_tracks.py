"""Evaluate rank predictions for identical public prefixes in paired test games."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, bucket, private_setup, replay
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.joint import Joint
from junqi.training.storage import records


def predict(search, e, history):
    probs = search.distribution(e, history)
    if search.joint is not None:
        return Joint(e, probs, search.joint).rows
    return probs.tolist()


def score(files, models):
    totals = defaultdict(list)
    games = 0
    for file in files:
        for r in records(file):
            if r["game"] % 2 == 0:
                continue
            b = r["initial"]
            if bucket(b[30:]) != 9 or bucket([-x for x in b[:30][::-1]]) != 9:
                raise ValueError("test games only")
            replay(r)
            games += 1
            mem = [Memory(private_setup(b, p), p, r["first"]) for p in (0, 1)]
            for k, event in enumerate(r["events"]):
                if k % 7 == 0:
                    p = event[0]
                    history = mem[p].history
                    e = Evidence(history)
                    probs = np.array([predict(m, e, history) for m in models])
                    for j, t in enumerate(ORIGINS):
                        if t not in e.location or len(e.options[t]) == 1:
                            continue
                        y = abs(b[59 - t if p else t]) - 1
                        row = probs[:, j]
                        metrics = np.stack(
                            (row.argmax(1) == y, -np.log(np.maximum(row[:, y], 1e-12)))
                        )
                        totals["live"].append(metrics)
                        if e.steps[t]:
                            totals["moved"].append(metrics)
                        if e.location[t] >= 30:
                            totals["invader"].append(metrics)
                        if 11 in e.options[t]:
                            totals["mine"].append((row[:, 10] - int(y == 10)) ** 2)
                for m in mem:
                    m.push(event)
    return dict(
        games=games,
        results={
            k: dict(n=len(rows), mean=np.mean(rows, axis=0).tolist()) for k, rows in totals.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = score(args.files, [load_actor(f).search for f in args.models])
    print(json.dumps(dict(models=args.models, **result)))
