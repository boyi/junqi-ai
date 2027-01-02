"""Score all legal contacts, including declined ones, on complete held-out games."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi import challenge191
from junqi.models.battle202 import load
from scripts.labels202 import extract


def controls(path):
    from scripts.fresh198 import games
    from scripts.fresh202 import schedule

    with path.open() as src:
        for (i, b, f), r in zip(schedule(), map(json.loads, src), strict=True):
            if (i, f) != (r["block"], r["first"]) or games.ev.arena.result(
                b, f, r["events"]
            ) != r["score"]:
                raise ValueError("invalid reference")
            yield i, b, f, r


@torch.no_grad()
def metrics(values, labels):
    # Return sums to preserve per-attack weighting in the block bootstrap.
    y = torch.tensor(labels, dtype=torch.long)
    correct = values[torch.arange(len(y)), y]
    if (correct <= 0).any() or not torch.isfinite(values).all():
        raise ValueError("invalid probabilities")
    brier = (values - torch.nn.functional.one_hot(y, 4)).square().sum(1)
    return [
        -correct.double().log().sum().item(),
        brier.double().sum().item(),
        (values.argmax(1) == y).sum().item(),
    ]


@torch.no_grad()
def assess(model, rows):
    if not rows:
        return np.zeros(7)
    features = torch.tensor([x for x, _ in rows], dtype=torch.float32)
    y = [t for _, t in rows]
    return np.array(
        [
            len(rows),
            *metrics(features[:, :4], y),
            *metrics(model(features).softmax(1), y),
        ]
    )


def aggregate(source, model, search, *, volunteers=False):
    stats = {}
    labels = Counter()
    for i, b, f, record in source:
        h = record["events"]
        parts = [[], []]
        for k, m, x, y, played in extract(b, f, h, search):
            if volunteers and h[k][0] != 0:
                continue
            parts[int(played)].append((x, y))
            labels[played, y] += 1
        if i not in stats:
            stats[i] = np.zeros((2, 7))
        for subset, rows in enumerate(parts):
            stats[i][subset] += assess(model, rows)
    return np.asarray(list(stats.values())), labels


def report(values, *, intervals):
    if not len(values):
        print("No complete games")
        return
    print("groups", len(values))
    ids = np.random.default_rng(2020).integers(len(values), size=(10000, len(values)))
    for name, z in zip(
        ("unplayed", "played", "all"),
        (values[:, 0], values[:, 1], values.sum(1)),
        strict=True,
    ):
        n = z[:, 0].sum()
        if n == 0:
            print(name, 0)
            continue
        mean = z.sum(0)[1:] / n
        print(name, int(n), "baseline", mean[:3], "learned", mean[3:])
        if intervals:
            samples = z[ids].sum(1)
            valid = samples[:, 0] > 0
            changes = (samples[:, 4:] - samples[:, 1:4])[valid] / samples[valid, :1]
            print(
                "difference",
                mean[3:] - mean[:3],
                "CI",
                np.quantile(changes, [0.025, 0.975], axis=0),
            )


def records(folder):
    from scripts.reexposure_audit import human

    for i, (b, f, h) in enumerate(human(folder)):
        yield i, b, f, {"events": h}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--weights", type=Path, default=Path("configs/battle202.json"))
    p.add_argument("--volunteers", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    net = load(json.loads(a.weights.read_text()))
    search = challenge191.load()[1].player.actor.search
    data = records(a.path) if a.volunteers else controls(a.path)
    stats, labels = aggregate(data, net, search, volunteers=a.volunteers)
    print(labels)
    report(stats, intervals=not a.volunteers)
