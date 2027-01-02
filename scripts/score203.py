"""Estimate aggregate immediate retaliation probabilities on untouched games."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi import challenge191
from junqi.models.reply_rate import load
from scripts.samples203 import extract


def models(path):
    d = json.loads(path.read_text())
    return load(d["contact"]), load(d["context"])


def controls(path):
    from scripts.fresh203 import games, schedule

    with path.open() as src:
        for (i, b, f), r in zip(schedule(), map(json.loads, src), strict=True):
            if (i, f) != (r["block"], r["first"]) or games.ev.arena.result(
                b, f, r["events"]
            ) != r["score"]:
                raise ValueError("mismatched control")
            yield i, b, f, r


def volunteers(path):
    from scripts.reexposure_audit import human

    for i, (b, f, h) in enumerate(human(path)):
        yield i, b, f, {"events": h}


def loss(p, y):
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("invalid probabilities")
    # The upper endpoint is possible for a guaranteed *opportunity* even
    # when the opponent has no reason to play it. Clip all methods equally.
    chance = np.where(y, p, 1 - p)
    return -np.log(np.maximum(chance, 1e-7)), (p - y) ** 2


def scores(x, y, z, net):
    small, full = net
    p = np.asarray([full.constant, small.conditional(x), full.conditional(x)])
    # Columns: frequency, 202 features only, with reply context.
    # The last unconditional column assumes every opportunity is used.
    result = np.zeros((2, 15))
    for k, values in enumerate((x[0] * np.append(p, 1.0), np.append(p, 1.0))):
        if k and y != 1:
            continue
        nll, brier = loss(values, int(z > 0))
        result[k] = [1, z == 1, z == 2, *values, *nll, *brier]
    return result


def aggregate(source, net, search, only=None):
    totals = {}
    for i, b, f, r in source:
        block = totals.setdefault(i, np.zeros((2, 15)))
        for _, _, x, y, z in extract(b, f, r["events"], search, only=only):
            block += scores(x, y, z, net)
    return np.array(list(totals.values()))


def report(totals, *, intervals):
    print("groups", len(totals))
    if not len(totals):
        return
    ids = np.random.default_rng(20301).integers(len(totals), size=(10000, len(totals)))
    for k, name in enumerate(("all", "opportunities")):
        t = totals[:, k]
        result = t.sum(axis=0)
        n = result[0]
        print(name, int(n), "capture/trade", result[1:3].astype(int))
        if not n:
            continue
        for j, label in enumerate(("constant", "contact", "context", "always")):
            if k and j == 3:
                continue
            print(
                label,
                "predicted",
                round(result[3 + j], 4),
                "NLL/Brier",
                result[[7 + j, 11 + j]] / n,
            )
        if intervals:
            boot = t[ids].sum(axis=1)
            boot = boot[boot[:, 0] > 0]
            for j, label in enumerate(("constant", "contact")):
                delta = (boot[:, 9] - boot[:, 7 + j]) / boot[:, 0]
                print(
                    "context minus",
                    label,
                    (result[9] - result[7 + j]) / n,
                    np.quantile(delta, [0.025, 0.975]),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--volunteers", action="store_true")
    p.add_argument("--weights", type=Path, default=Path("configs/reply203.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    net = models(a.weights)
    search = challenge191.load()[1].player.actor.search
    rows = volunteers(a.path) if a.volunteers else controls(a.path)
    result = aggregate(rows, net, search, only=0 if a.volunteers else None)
    report(result, intervals=not a.volunteers)
