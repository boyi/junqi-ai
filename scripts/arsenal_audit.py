"""Compare calibrated plan probabilities on the exact same masked positions."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import replay, rotate
from junqi.models.arsenal import Arsenal, marginals, probability
from junqi.models.formation import restore_into
from junqi.models.policy import load_actor
from junqi.models.pursuit import conditions, encode, estimate, mask, possible
from junqi.search.evidence import Evidence
from junqi.search.opportunity import incumbent
from junqi.search.sampling import token_support
from junqi.training.storage import records
from scripts.pursuit_examples import labels, positions
from scripts.pursuit_pairs import load


def initialize(path, states):
    global actor, models
    torch.set_num_threads(1)
    actor = load_actor(path)
    models = [restore_into(Arsenal(), load(s)) for s in states]


@torch.no_grad()
def forecast(v, moves):
    ev = Evidence(v.history, stable_sampling=True)
    support = token_support(ev)
    tests = [conditions(v, ev, m) for m in moves]
    queries = torch.tensor([mask(q) for q in tests])
    valid = torch.tensor([possible(ev, q) for q in tests])
    x = torch.tensor([encode(ev, v)], dtype=torch.float32)
    prior = actor.search.pursuit(x)
    original = torch.tensor([incumbent(actor.search, v, ev)])
    scores = [estimate(t, queries) for t in [original, prior]]
    for net in models:
        gate, weights = net(x, prior)
        scores.extend(
            [
                estimate(marginals(gate, weights), queries),
                probability(gate, weights, queries),
            ]
        )
    threats = [sum(bool(support[t] - ok) for t, ok in q.items()) for q in tests]
    return threats, [(s * valid).tolist() for s in scores]


def evaluate(item):
    k, path = item
    rows = []
    for r in records(path):
        for t, p, v, moves in positions(r):
            threats, scores = forecast(v, moves)
            # Only the referee can access the actual arrangement, after forecasts.
            real = replay(r, t).get_global_state()[0]
            if p:
                real = [-x for x in real[::-1]]
            y = labels(real, v, moves)
            played = rotate(r["events"][t][1:3], p)
            rows.append(
                {
                    "family": path.parent.name,
                    "file": path.name,
                    "board": k * 8 + (r["game"] - 1) // 4,
                    "g": r["game"],
                    "t": t,
                    "p": p,
                    "actions": moves,
                    "played": played,
                    "threats": threats,
                    "scores": scores,
                    "actual": y,
                }
            )
    return rows


def summarize(rows):
    y = np.array([a for r in rows for a in r["actual"]])
    x = np.array([q for r in rows for q in zip(*r["scores"], strict=True)])
    g = np.array([r["board"] for r in rows for _ in r["actual"]])
    n = np.array([a for r in rows for a in r["threats"]])
    if not len(y) or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("invalid probabilities")
    print("views", len(rows), "threats", sorted(Counter(n.tolist()).items()))
    loss = (x - y[:, None]) ** 2
    for name, keep in [("all", n >= 0), ("single", n == 1), ("several", n >= 2)]:
        if not keep.any():
            continue
        groups = np.unique(g[keep])
        w = np.bincount(g[keep])[groups]
        s = np.array([loss[(g == b) & keep].sum(0) for b in groups])
        ids = np.random.default_rng(6001).choice(len(w), (10000, len(w)))
        z = s[ids].sum(1) / w[ids].sum(1)[:, None]
        print(
            name,
            "boards",
            len(groups),
            "n",
            int(keep.sum()),
            "success",
            int(y[keep].sum()),
            "forecast",
            x[keep].sum(0).round(3),
            "Brier",
            loss[keep].mean(0).round(7),
        )
        print(
            "joint minus others",
            np.quantile(z[:, -1:] - z[:, :-1], [0.025, 0.975], axis=0).round(7),
        )
    for c in [0.35, 0.65, 0.8]:
        k = x[:, -1] >= c
        if k.any():
            print(
                "cutoff",
                c,
                "n",
                int(k.sum()),
                "actual",
                round(y[k].mean(), 4),
                "forecast",
                round(x[k, -1].mean(), 4),
            )


def run(source, out, actor, states, workers):
    paths = sorted(source.glob("*/*.jsonl"))
    if not paths:
        raise ValueError("missing swap records")
    with (
        out.open("x") as stream,
        ProcessPoolExecutor(
            workers, initializer=initialize, initargs=(actor, states)
        ) as pool,
    ):
        for group in pool.map(evaluate, enumerate(paths)):
            for r in group:
                print(json.dumps(r), file=stream)
    summarize(list(records(out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "out", "actor"):
        p.add_argument(name, type=Path)
    p.add_argument("states", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
