"""Fit one flag posterior and two conditional advantages from paired HQ rollouts."""

import argparse
import json
from math import log
from pathlib import Path

import numpy as np

from junqi.training.storage import records
from scripts.hq_model import Offer

TRAIN = ("history", "dev", "reserve", *(f"hold{i}" for i in range(81, 86)))
VALID = ("hold86", "hold87")
MODES = ("fit", "raw", "flat")


def features(o):
    p = np.clip(o.prior, 1e-6, 1 - 1e-6)
    a, b = np.split(np.asarray(o.clues), 2)
    # The flag logit changes sign when the two targets trade places.
    flag = np.r_[log(p / (1 - p)), a - b]
    value = np.r_[1, o.context, a, b, p]
    return flag, value


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def samples(root, groups):
    for group in groups:
        for row in records(root / (group + ".hq")):
            yield group, row


def train(root):
    flags, values, hits, diffs = [], [], [], []
    for _, row in samples(root, TRAIN):
        flag, value = features(Offer(**row["offer"]))
        flags.append(flag)
        values.append(value)
        hits.append(float(row["hit"]))
        a, b, c, d = row["scores"]
        diffs.append([a - b, c - d])
    x, y = np.asarray(flags), np.asarray(values)
    # Damped logistic fit, no intercept for the flag. Ridge for both payoffs.
    w = np.zeros(x.shape[1])
    penalty = 8 * np.eye(len(w))
    for _ in range(20):
        p = sigmoid(x @ w)
        curvature = (x.T * (p * (1 - p))) @ x + penalty
        w += np.linalg.solve(curvature, x.T @ (hits - p) - penalty @ w)
    reg = 64 * np.eye(y.shape[1])
    reg[0, 0] = 0
    payoff = np.linalg.solve(y.T @ y + reg, y.T @ diffs)
    return {"flag": w.tolist(), "payoff": payoff.tolist()}


def estimate(model, o, mode="fit"):
    x, y = features(o)
    prob = {"flat": 0.5, "fit": float(sigmoid(x @ model["flag"])), "raw": o.prior}[mode]
    a, b = y @ model["payoff"]
    return prob, float(np.clip(a, 0, 1)), float(np.clip(b, -1, 1))


def select(old, o, values, margin):
    if old not in (o.attack, o.other):
        raise ValueError("missing incumbent")
    prob, a, b = values
    gain = prob * a + (1 - prob) * b
    if gain > margin:
        return o.attack
    if gain < -margin:
        return o.other
    return old


def measure(model, root, groups, mode, margin):
    """Fast proxy. Count at most the first switch in each game and seat."""
    errors = []
    switches = {}
    for group, r in samples(root, groups):
        i, f, _, side = r["key"]
        key = (group, i, f, side)
        offer = Offer(**r["offer"])
        e = estimate(model, offer, mode)
        errors.append((e[0] - r["hit"]) ** 2)
        m = select(r["old"], offer, e, margin)
        if m != r["old"] and key not in switches:
            a, b, c, d = r["scores"]
            gain = a - b if r["hit"] else c - d
            switches[key] = gain if m == offer.attack else -gain
    return {
        "n": len(errors),
        "brier": float(np.mean(errors)),
        "changes": len(switches),
        "net": sum(switches.values()),
    }


def fit(root, target):
    model = train(root)
    trials = []
    for margin in (0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30):
        s = measure(model, root, VALID, "fit", margin)
        trials.append((s["net"], margin))
        print(margin, s)
    model["margin"] = max(trials)[1]
    for mode in MODES:
        print(mode, model["margin"], measure(model, root, VALID, mode, model["margin"]))
    with target.open("x") as stream:
        json.dump(model, stream, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    fit(**vars(parser.parse_args()))
