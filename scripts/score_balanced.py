"""Measure sampling error on frozen masked prefixes, one game per test opening."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zlib import crc32

import numpy as np
import torch

from junqi._engine import Game, armies, relays
from junqi.envs.game import Memory, bucket, private_setup, replay
from junqi.models.policy import load_actor
from junqi.search import balanced
from junqi.search.defences import danger, options, sample
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.sampling import token_support
from junqi.training.storage import records

METHODS = ("matching", "projected", "balanced")
DRAWS = 16


def projected(v, e, rows, *, single):
    """Same projected weights, either independent draws or one shared batch."""
    if single:
        x = balanced.weights(e, rows)
        seed = crc32(str((v.board, v.history, "calibration-single")).encode())
        batch = [armies(x, 1, seed + i)[0] for i in range(DRAWS)]
    else:
        batch = balanced.assignments(v, e, rows, tag="calibration", count=DRAWS)
    for world in batch:
        ranks = dict(zip(ORIGINS, world, strict=True))
        board = list(v.board)
        for cell, token in e.at.items():
            board[cell] = -ranks[token]
        yield board


def estimates(search, v):
    """Compute all predictions before giving the scorer the true position."""
    e = Evidence(v.history)
    rows = search.distribution(e, v.history).tolist()
    support = token_support(e)
    cells = [i for i, t in e.at.items() if len(support[t]) > 1]
    guard = Guard(v, e)
    by_token = dict(zip(ORIGINS, rows, strict=True))
    breaches = set()
    guard.exposure(v, {i: by_token[t] for i, t in e.at.items()}, breaches=breaches)
    moves = options(v, guard, breaches)
    if len(moves) < 2:
        moves = []
    # Fail loudly in this diagnostic if projection is ill-conditioned.
    batches = [
        list(sample(v, e, rows, tag="calibration", count=DRAWS)),
        list(projected(v, e, rows, single=True)),
        list(projected(v, e, rows, single=False)),
    ]
    probs = np.zeros((len(batches), len(cells), 12))
    raids = np.zeros((len(batches), len(moves)))
    for k, boards in enumerate(batches):
        for board in boards:
            for j, i in enumerate(cells):
                probs[k, j, -board[i] - 1] += 1 / DRAWS
        if moves:
            raids[k] = np.array(danger(v, boards, moves, relays)) / DRAWS
    return cells, [e.steps[e.at[i]] > 0 for i in cells], probs, moves, raids


def measure(row, report, truth, quiet):
    cells, moved, probabilities, moves, risks = report
    mask = np.array(cells, dtype=int) >= 30
    labels = np.eye(12)[[-truth[i] - 1 for i in cells]]
    error = ((probabilities - labels) ** 2).sum(axis=2)
    for name, select in (("live", slice(None)), ("moved", moved), ("invader", mask)):
        values = error[:, select]
        row[name] += values.shape[1]
        for k, method in enumerate(METHODS):
            row[name + "_" + method] += float(values[k].sum())
    if moves:
        y = np.array(relays(truth, quiet, moves))
        row["raid"] += len(y)
        row["positive"] += int(y.sum())
        row["negative"] += int((~y).sum())
        for method, p in zip(METHODS, risks, strict=True):
            row["raid_" + method] += float(((p - y) ** 2).sum())
            row["positive_" + method] += int(((p == 0) & y).sum())
            row["negative_" + method] += int(((p > 0) & ~y).sum())


def audit(search, rec):
    b = rec["initial"]
    if bucket(b[30:]) != 9 or bucket([-x for x in b[:30][::-1]]) != 9:
        raise ValueError("test games only")
    replay(rec)
    mem = [Memory(private_setup(b, p), p, rec["first"]) for p in (0, 1)]
    game = Game(b, rec["first"])
    row = Counter()
    for k, event in enumerate(rec["events"]):
        p = event[0]
        if k % 9 == (rec["game"] // 2) % 9:
            v = mem[p].decision()
            report = estimates(search, v)
            truth = game.get_global_state()[0]
            if p:
                truth = [-x for x in truth[::-1]]
            measure(row, report, truth, v.quiet)
            row["positions"] += 1
        for m in mem:
            m.push(event)
        game.step(tuple(event[1:3]))
    return row


def summary(rows, seed):
    """Paired resampling by opening, retaining all correlated events."""
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(rows), size=(5000, len(rows)))
    result = {}
    for name in ("live", "moved", "invader", "raid", "positive", "negative"):
        n = np.array([r[name] for r in rows])
        if not n.sum():
            continue
        totals = np.array([[r[name + "_" + t] for t in METHODS] for r in rows])
        diff = (totals[:, 2] - totals[:, 0])[indices].sum(1)
        denom = n[indices].sum(1)
        valid = denom > 0
        result[name] = dict(
            n=int(n.sum()), means=dict(zip(METHODS, (totals.sum(0) / n.sum()).tolist())),
            delta95=np.quantile(diff[valid] / denom[valid], [0.025, 0.975]).tolist(),
        )
    return dict(games=len(rows), positions=sum(r["positions"] for r in rows), metrics=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=391314)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    search = load_actor(args.model).search
    if search.joint is not None:
        parser.error("expected a model without a joint layout prior")
    seen = set()
    rows = []
    for file in args.files:
        for rec in records(file):
            if rec["game"] % 2:
                key = tuple(rec["initial"])
                if key in seen:
                    raise ValueError("repeated test opening")
                seen.add(key)
                rows.append(audit(search, rec))
    print(json.dumps(summary(rows, args.seed), indent=2))
