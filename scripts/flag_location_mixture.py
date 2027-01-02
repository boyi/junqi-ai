"""Separate the probability of a ring from the flag side under each layout."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.models import flag_cover
from junqi.models import headquarters as hq
from scripts import flag_location_fit as fit
from scripts.flag_location_rows import HOLD, TRAIN


def mixture(rows, k):
    return {
        "ring": fit.fit([r for r in rows if r["ring"]], k).weights,
        "other": fit.fit([r for r in rows if not r["ring"]], k).weights,
        "gate": fit.fit([r for r in rows if any(r["rings"])], k, gate=True).weights,
    }


def left(model, r):
    return flag_cover.probability(model, r["x"], r["rings"], r["z"])


def train(rows):
    if {r["key"][0] for r in rows} != set(TRAIN):
        raise ValueError("training batches only")
    a = [r for r in rows if r["key"][0] in TRAIN[:-2]]
    b = [r for r in rows if r["key"][0] in TRAIN[-2:]]

    def validate(k):
        candidate = mixture(a, k)
        return sum((left(candidate, r) - (r["flag"] == 1)) ** 2 for r in b) / len(b)

    valid = {k: validate(k) for k in fit.RIDGE}
    penalty = min(valid, key=valid.get)
    print("validation", valid, "chosen", penalty)
    return dict(mixture(rows, penalty), penalty=penalty, train=TRAIN)


def metrics(rows, base, mix):
    y = np.array([r["flag"] == r["target"] for r in rows])
    z = np.array(
        [[hq.sigmoid(r["x"][0]), base.left(r["x"]), left(mix, r)] for r in rows]
    )
    pred = np.where(np.array([r["target"] == 1 for r in rows])[:, None], z, 1 - z)
    print(
        len(rows),
        int(y.sum()),
        "brier",
        np.mean((pred - y[:, None]) ** 2, axis=0).round(5),
    )
    flipped = np.mean((pred - (~y)[:, None]) ** 2, axis=0)
    print(
        "swapped brier",
        flipped.round(5),
        "paired",
        ((np.mean((pred - y[:, None]) ** 2, axis=0) + flipped) / 2).round(5),
    )
    for p in pred.T:
        low = p <= 0.1
        print(int(low.sum()), int(y[low].sum()), round(float(p[low].sum()), 2))


def report(rows, base, mix):
    held = [r for r in rows if r["key"][0] in HOLD]
    if held:
        metrics(held, base, mix)
        # The fourth rival layout in each fixed four-group cycle is random.
        random = [
            r for r in held if r["key"][2] == 0 and ((r["key"][1] - 1) // 4) % 4 == 3
        ]
        print("random")
        metrics(random, base, mix)
    else:
        for style in ("ring", "random", "mirror"):
            print(style)
            metrics([r for r in rows if r["key"][0] == style], base, mix)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args()
    with a.rows.open() as f:
        rows = list(map(json.loads, f))
    base = hq.Model(json.loads(Path("configs/location186.json").read_text())["weights"])
    if a.fresh:
        mix = json.loads(a.model.read_text())
        if {r["key"][0] for r in rows} != {"ring", "random", "mirror"}:
            p.error("expected all three stress tests")
    else:
        mix = train([r for r in rows if r["key"][0] in TRAIN])
        with a.model.open("x") as out:
            print(json.dumps(mix, separators=(",", ":")), file=out)
    report(rows, base, mix)
