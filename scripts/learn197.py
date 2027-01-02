"""Fit a conservative exchange decision on terminal deltas, holding batches together."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from junqi.models import gate_return as est
from junqi.search import gate_trade
from scripts import pairs197, strike_rows
from scripts.pairs197 import games

PENALTIES = (4, 16, 64, 256, 1024)


def ridge(x, y, penalty):
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1
    z = (x - center) / scale
    weights = (
        np.linalg.solve(z.T @ z + penalty * np.eye(x.shape[1]), z.T @ (y - y.mean()))
        / scale
    )
    return est.Model(
        tuple(round(float(q) * est.SCALE) for q in weights),
        round(float(y.mean() - center @ weights) * est.SCALE),
    )


def fit(rows):
    groups = np.array([r["key"][0] for r in rows])
    if set(groups) != set(strike_rows.SPLITS["train"]):
        raise ValueError("all training groups and no test groups required")
    x = np.array([r["x"] for r in rows], dtype=float)
    y = np.array([r["delta"] for r in rows], dtype=float)
    print("zero baseline MSE", float(np.mean(y**2)))
    trials = {}
    for penalty in PENALTIES:
        pred = np.zeros_like(y)
        for name in sorted(set(groups)):
            is_test = groups == name
            m = ridge(x[~is_test], y[~is_test], penalty)
            pred[is_test] = [m.predict(q) for q in x[is_test]]
        trials[penalty] = float(np.mean((pred - y) ** 2))
        print(
            "cv",
            penalty,
            trials[penalty],
            int(sum(pred > 0.05)),
            float(sum(y[pred > 0.05])),
        )
    choice = min(PENALTIES, key=trials.get)
    return ridge(x, y, choice)


@torch.no_grad()
def validate(job, row, actor):
    trial = pairs197.audit(job, row, actor, gate_trade.propose)
    if not trial:
        return
    v, old, offer = trial
    key, _, _, _, y, _ = job
    x = est.features(actor, v, old, offer)
    return {
        "key": key,
        "x": x,
        "delta": row["score"] - y,
        "base": y,
        "protected": gate_trade.preserve_attack(actor, v, old, offer),
    }


def checked(files, split):
    for r in strike_rows.source(files, split):
        if games.ev.arena.result(r["board"], r["first"], r["events"]) != r["score"]:
            raise ValueError("invalid reference")
        yield r


def read(files, split, results):
    games.ev.web.setup()
    with results.open() as f:
        it = pairs197.jobs(checked(files, split))
        for job, row in zip(it, map(json.loads, f), strict=True):
            data = validate(job, row, games.ev.web.player.actor)
            if data:
                yield data


def report(rows, pick):
    used = [r for r in rows if pick(r["x"])]
    print(
        len(used),
        sum(r["base"] for r in used),
        sum(r["delta"] for r in used),
        Counter(r["delta"] for r in used),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "past"])
    p.add_argument("results", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args()
    samples = list(read(a.files, a.split, a.results))
    print("eligible", len(samples))
    report(samples, lambda _: True)
    report([r for r in samples if r["protected"]], lambda _: True)
    report(samples, lambda x: x[-1] > 0.05)
    if a.split == "train":
        model = fit(samples)
        with a.model.open("x") as f:
            print(json.dumps(asdict(model)), file=f)
    else:
        model = est.Model.load(a.model)
        y = np.array([r["delta"] for r in samples])
        pred = np.array([model.predict(r["x"]) for r in samples])
        print("predicted range", pred.min(), pred.max())
        print("zero baseline and fitted MSE", np.mean(y**2), np.mean((y - pred) ** 2))
        report(samples, lambda x: model.predict(x) > 0.05)
