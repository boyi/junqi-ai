"""Evaluate all four frozen comparisons on identical, fully searched branches."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.search.advantage import model
from junqi.training.storage import records
from scripts.advantage_transfer import passes


def diagnostic(path):
    rows = list(records(path))
    if not rows or len(rows) != len({r["board"] for r in rows}):
        raise ValueError("expected distinct validation boards")
    return rows[len(rows) // 2 :]


def delta(outcomes):
    if len(outcomes) != 2 or any(x not in (0, 0.5, 1) for x in outcomes):
        raise ValueError("expected two game scores")
    return outcomes[1] - outcomes[0]


def verify(teacher, complete):
    if not teacher or len(teacher) != len(complete):
        raise ValueError("incomplete full-search records")
    for planned, played in zip(teacher, complete, strict=True):
        if planned != {k: v for k, v in played.items() if k != "full"}:
            raise ValueError("teacher and full search disagree on prefix")
    return np.array([delta(r["full"]) for r in complete], dtype=float)


def compare(teacher, rows, config):
    weights, margin = model(config["weights"], config["margin"])
    masks = []
    for case, r in zip(teacher, rows, strict=True):
        if any(case[k] != r[k] for k in ("game", "board", "ply", "actions")):
            raise ValueError("misaligned candidate pair")
        masks.append(all(passes(r[k], weights, margin) for k in ("x", "check")))
    if sum(masks) != config["test"]["accepted"]:
        raise ValueError("inconsistent gate count")
    return np.array(masks, dtype=bool)


def summary(values):
    return {
        "n": len(values),
        "better": int((values > 0).sum()),
        "worse": int((values < 0).sum()),
        "unchanged": int((values == 0).sum()),
        "gain": float(values.sum()),
    }


def report(data, ablations, original, full):
    teacher = diagnostic(data / "teacher-c.jsonl")
    truth = verify(teacher, list(records(full)))
    arms = {"original": (data / "c.jsonl", original)}
    for name in ("student", "targets", "both"):
        arms[name] = (ablations / f"{name}-c.jsonl", ablations / f"{name}.json")
    switches = {}
    labels = {}
    for name, (samples, config) in arms.items():
        rows = diagnostic(samples)
        switches[name] = compare(teacher, rows, json.loads(config.read_text()))
        labels[name] = np.array([delta(r["scores"]) for r in rows])
    if not np.array_equal(labels["original"], labels["student"]) or not np.array_equal(
        labels["targets"], labels["both"]
    ):
        raise ValueError("ablation outcomes must match")
    quality = {}
    for name in ("original", "targets"):
        target = labels[name]
        quality[name] = {
            "mean_squared_error": float(np.mean((target - truth) ** 2)),
            "same_sign": int(np.sum(target * truth > 0)),
            "opposite_sign": int(np.sum(target * truth < 0)),
            "missed": int(np.sum((target == 0) & (truth != 0))),
            "spurious": int(np.sum((target != 0) & (truth == 0))),
        }
    old, new = switches["original"], switches["both"]
    change = (new.astype(float) - old) * truth
    # One row per original board, with both branches kept together in the resample.
    rng = np.random.default_rng(55603)
    boot = np.concatenate(
        [rng.choice(change, (250, len(change))).mean(axis=1) for _ in range(40)]
    )
    return {
        "opportunities": summary(truth),
        "quality": quality,
        "full": {name: summary(truth[mask]) for name, mask in switches.items()},
        "added": summary(truth[new & ~old]),
        "removed": summary(-truth[old & ~new]),
        "paired": summary(change),
        "per_decision": float(change.mean()),
        "interval": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "ablations", "original", "full"):
        p.add_argument(name, type=Path)
    print(json.dumps(report(**vars(p.parse_args())), indent=2, allow_nan=False))
