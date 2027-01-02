"""Choose regularization on development games, then freeze the behavior model."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.models import headquarters as hq
from scripts import flag_location_fit as fit
from scripts import hq_fit as val
from scripts import hq_model as hm

MODES = ("static", "signal", "both")
MARGINS = (0, 0.02, 0.05, 0.1, 0.15)


def vector(r, mode):
    return {"static": r["x"], "signal": r["signal"], "both": r["x"] + r["signal"]}[mode]


def valfit(rows):
    x = []
    y = []
    for r in rows:
        if r["offer"]:
            _, v = val.features(hm.Offer(**r["offer"]))
            a, b, c, d = r["scores"]
            x.append(v)
            y.append([a - b, c - d])
    x, y = np.array(x), np.array(y)
    reg = 64 * np.eye(x.shape[1])
    reg[0, 0] = 0
    return np.linalg.solve(x.T @ x + reg, x.T @ y)


def probability(model, r, mode):
    if mode == "flat":
        return 0.5
    return hq.Model(tuple(model[mode]["weights"])).left(vector(r, mode))


def decide(model, old, o, left, margin):
    if o is None:
        return old
    p = left if o.attack[1] == 1 else 1 - left
    _, v = val.features(o)
    w, l = v @ model["payoff"]
    return val.select(old, o, (p, np.clip(w, 0, 1), np.clip(l, -1, 1)), margin)


def action(model, r, mode, margin):
    offer = r["offer"]
    o = hm.Offer(**offer) if offer else None
    return decide(model, r["old"], o, probability(model, r, mode), margin)


def delta(r, new):
    """Look up paired referee outcomes only after selecting the move."""
    if new == r["old"]:
        return 0
    a, b, c, d = r["scores"]
    attack = r["offer"]["attack"]
    diff = a - b if r["flag"] == attack[1] else c - d
    return diff if new == attack else -diff


def train(rows):
    if {r["key"][0] for r in rows} != {"train", "dev"}:
        raise ValueError("only training and development samples allowed")
    tr = [r for r in rows if r["key"][0] == "train"]
    dev = [r for r in rows if r["key"][0] == "dev"]
    model = {"payoff": valfit(tr).round(10).tolist()}
    for mode in MODES:
        a, b = ([dict(r, x=vector(r, mode)) for r in part] for part in (tr, dev))
        candidates = {k: fit.fit(a, k) for k in (*fit.RIDGE, 256, 1024)}
        errors = {k: fit.brier(m, b) for k, m in candidates.items()}
        k = min(errors, key=errors.get)
        model[mode] = {"weights": candidates[k].weights, "penalty": k}
        print(mode, k, errors[k])
    mode = min(
        MODES,
        key=lambda m: sum(
            (probability(model, r, m) - (r["flag"] == 1)) ** 2 for r in dev
        ),
    )
    gains = {k: sum(delta(r, action(model, r, mode, k)) for r in dev) for k in MARGINS}
    print(mode, gains)
    model.update(mode=mode, margin=max(MARGINS, key=lambda k: (gains[k], k)))
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.rows.open() as src:
        model = train(
            [r for r in map(json.loads, src) if r["key"][0] in ("train", "dev")]
        )
    with a.output.open("x") as out:
        print(json.dumps(model, separators=(",", ":")), file=out)
