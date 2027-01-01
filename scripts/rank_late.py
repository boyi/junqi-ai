"""Freeze augmented fits before opening the reserved historical pairs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.search import advantage, monotone
from junqi.training.storage import records
from scripts import fit_monotone as fit
from scripts import rank_controls as controls


def load(path, groups):
    rows = list(records(path))
    seen = set()
    for r in rows:
        g, n, s, k = (r[key] for key in ("group", "game", "side", "movers"))
        key = g, n, s, k
        if (
            key in seen
            or g not in groups
            or not 1 <= n <= 4 * controls.archive.prev.SCHEDULE[g][1]
            or s not in (0, 1)
            or k not in range(2, 7)
            or r["attack"] not in (0, 1)
            or type(r["natural"]) is not bool
        ):
            raise ValueError("wrong split or duplicate opportunity")
        seen.add(key)
    if {(r["group"], r["side"]) for r in rows} != {
        (g, s) for g in groups for s in (0, 1)
    }:
        raise ValueError("missing game group or side")
    for field, width in (
        ("x", advantage.WIDTH),
        ("check", advantage.WIDTH),
        ("scores", 2),
    ):
        a = np.asarray([r[field] for r in rows], float)
        if (
            a.shape != (len(rows), width)
            or not np.isfinite(a).all()
            or (field == "scores" and not np.isin(a, [0, 0.5, 1]).all())
        ):
            raise ValueError("bad paired data")
    print(
        len(rows), Counter(r["movers"] for r in rows), sum(r["natural"] for r in rows)
    )
    return rows


def train(folder, mined):
    models, ids = fit.train(folder)
    x, y, *_ = fit.original.arrays([folder / f"both-{k}.jsonl" for k in "ab"])
    data = load(mined, controls.archive.games.GROUPS["train"])
    xx = np.vstack([x, [r["x"] for r in data]])
    yy = np.concatenate([y, [b - a for a, b in (r["scores"] for r in data)]])
    for mode in ("ridge", "net"):
        w = monotone.solve(xx, yy, mode)
        monotone.validate(w, mode)
        models[mode + "_late"] = w
    return models, ids


def pick(r, w):
    return int(
        all(
            r[k][advantage.RAID] <= 0 and advantage.score(w, r[k]) > 0
            for k in ("x", "check")
        )
    )


def compare(rows, w, old):
    before = np.array([pick(r, old) for r in rows])
    after = np.array([pick(r, w) for r in rows])
    ref = np.array([r["scores"][i] for r, i in zip(rows, before, strict=True)])
    score = np.array([r["scores"][i] for r, i in zip(rows, after, strict=True)])
    diff = score - ref
    blocks = Counter()
    for r, d in zip(rows, diff, strict=True):
        blocks[r["group"], (r["game"] - 1) // 4] += d
    rng = np.random.default_rng(154)
    totals = np.concatenate(
        [
            rng.choice(list(blocks.values()), (100, len(blocks))).sum(1)
            for _ in range(100)
        ]
    )
    return {
        "n": len(rows),
        "blocks": len(blocks),
        "hits": int((after == [r["attack"] for r in rows]).sum()),
        "changed": int((before != after).sum()),
        "total": float(score.sum()),
        "delta": float(diff.sum()),
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "interval": np.quantile(totals, [0.025, 0.975]).tolist(),
    }


def run(folder, full, mined, past, output):
    print("layouts", controls.layouts())
    models, ids = train(folder, mined)
    with output.open("x") as f:
        json.dump(
            {"ridge": models["ridge"], "net": models["net_late"]}, f, allow_nan=False
        )
    fit.diagnostics(
        folder, full, {k: w for k, w in models.items() if k.endswith("_late")}, ids
    )
    rows = load(past, controls.PREVIOUS)
    for key, data in (
        ("all", rows),
        ("two", [r for r in rows if r["movers"] == 2]),
        ("natural", [r for r in rows if r["natural"]]),
    ):
        if data:
            for name, w in models.items():
                print(key, name, compare(data, w, models["ridge"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "full", "mined", "past", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
