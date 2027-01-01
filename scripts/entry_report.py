"""Score policies on the same forks. Never count the two directions as two games."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi.models.entry_value import load
from scripts import entry_learning as train
from scripts.replan_eval import summary


def rules(models, r):
    x = r["x"]
    joint = models["joint"].forecast(x)
    return {
        "direct": True,
        "no_certain_reply": not r["offer"]["certain"],
        "scores": models["scores"].accept(x),
        "joint": joint.gap > 0,
    }


def report(rows, models, mean, width):
    hits = [r for r in rows if "at" in r]
    base = [r["base"] for r in rows]
    print(len(base), Counter(base), "opportunities", len(hits))
    if not hits:
        return
    y = np.array([train.labels(r) for r in hits])
    print("direct/wait/clear/recapture/flags", y.mean(0).round(5))
    print("constant", ((mean - y) ** 2).mean(0).round(5))
    prior = np.array([r["x"][50] for r in hits])
    print("clear prior", np.mean((prior - y[:, 2]) ** 2).round(5))
    joint = models["joint"]
    for key, net in models.items():
        pred = np.array([list(vars(net.forecast(r["x"])).values()) for r in hits])
        delta = pred - y
        print(
            key,
            "MSE",
            (delta[:, : 6 if key == "joint" else 2] ** 2).mean(0).round(5),
            "gap",
            ((delta[:, 0] - delta[:, 1]) ** 2).mean().round(5),
        )
    choices = [rules(models, r) if "at" in r else {} for r in rows]
    for key in rules(models, hits[0]):
        scores = []
        selected = 0
        for r, table in zip(rows, choices, strict=True):
            if not table:
                scores.append(r["base"])
                continue
            selected += int(table[key] == r.get("quiet", True))
            scores.append(r["direct" if table[key] else "wait"][0])
        print(key, selected, Counter(scores), summary(scores, base, width))
    if width == 4:
        for r in hits:
            if r["base"] != r["score"]:
                est = joint.forecast(r["x"])
                print(
                    r["group"],
                    r["game"],
                    r["at"] + 1,
                    r["base"],
                    r["score"],
                    "predicted gain",
                    round(est.gap, 4),
                    "recapture",
                    round(est.lost, 4),
                )


def run(folder, strong, split):
    torch.set_num_threads(1)
    models = {k: load(folder / f"{k}.pt") for k in ("joint", "scores")}
    for mode in ("early", "delay"):
        sample = train.read(folder, mode, "train")
        mean = np.mean([train.labels(r) for r in sample if "at" in r], axis=0)
        if strong:
            with strong.open() as f:
                rows = list(map(json.loads, f))
            print("search", strong)
            report(rows, models, mean, 4)
            return
        print(split, mode)
        report(train.read(folder, mode, split), models, mean, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--strong", type=Path)
    parser.add_argument("--split", default="held", choices=("train", "dev", "held"))
    run(**vars(parser.parse_args()))
