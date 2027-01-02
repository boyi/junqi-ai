"""Fit on grouped 140 terminal returns, holding out entire batches during selection."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from junqi.models.lineup import SCALE, Score, encode
from scripts import early_fit
from scripts import reexposure_games as games

TRAIN = ("163", "163b", *early_fit.COHORTS)
PAST = ("172", "173", "175")
RIDGE = (4, 16, 64, 256, 1024)


def source(paths, groups):
    for group, path in zip(groups, paths, strict=True):
        records = games.stream(path)
        for a, b in zip(records, records, strict=True):
            if (a["group"], b["group"], a["first"], b["first"]) != (
                group,
                group,
                0,
                1,
            ) or a["board"] != b["board"]:
                raise ValueError("mismatched initiative pair")
            board = a["board"]
            yield (
                group,
                board[30:],
                games.flip(board)[30:],
                (a["score"] + b["score"] - 1) / 2,
            )


def data(rows, extended):
    x = np.array(
        [np.subtract(encode(a, extended), encode(b, extended)) for _, a, b, _ in rows],
        dtype=float,
    )
    return x, np.array([t for _, _, _, t in rows])


def ridge(x, y, penalty):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def stats(y, own):
    if not len(y) or len(y) != len(own) or len(y) % 2:
        raise ValueError("need full opponent blocks")
    # Consecutive pairs are web and p4 against the same rival, each averaged over initiative.
    margins = y[1::2] - y[::2]
    choose = own[1::2] > own[::2]
    return {
        "pairs": len(y),
        "web": float(y[::2].sum() + len(y) / 4),
        "p4": float(y[1::2].sum() + len(y) / 4),
        "pick": int(choose.sum()),
        "gain": float(margins[choose].sum()),
        "against_p4": float(-margins[~choose].sum()),
    }


def fit(rows):
    groups = np.array([g for g, *_ in rows])
    if set(groups) != set(TRAIN):
        raise ValueError("training batches only")
    costs = {}
    for ext in (False, True):
        x, y = data(rows, ext)
        for penalty in RIDGE:
            p = np.zeros_like(y)
            for g in TRAIN:
                mask = groups == g
                p[mask] = x[mask] @ ridge(x[~mask], y[~mask], penalty)
            costs[ext, penalty] = float(np.mean((p - y) ** 2))
            print(
                "validation",
                ext,
                penalty,
                "neutral",
                float(np.mean(y * y)),
                "mse",
                costs[ext, penalty],
                flush=True,
            )
    ext, penalty = min(costs, key=costs.get)
    weights = ridge(*data(rows, ext), penalty)
    score = Score(ext, tuple(round(float(w) * SCALE) for w in weights))
    return {"train": TRAIN, "penalty": penalty, **asdict(score)}


def load(path):
    d = json.loads(path.read_text())
    w = d["weights"]
    if tuple(d["train"]) != TRAIN or d["penalty"] not in RIDGE:
        raise ValueError("unexpected deployment model")
    return Score(d["extended"], tuple(w))


def predict(score, rows):
    # The choice between two armies is made on own scores alone.
    own = np.array([score(a) for _, a, _, _ in rows])
    y = np.array([r[3] for r in rows])
    result = stats(y, own)
    # The relative estimate is only checked after play, when both armies are public.
    p = (own - np.array([score(b) for _, _, b, _ in rows])) / SCALE
    return dict(
        result,
        neutral=round(float(np.mean(y * y)), 6),
        mse=round(float(np.mean((y - p) ** 2)), 6),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        model = load(a.model)
        rows = list(source(a.paths, PAST))
        for g in PAST:
            print(g, predict(model, [r for r in rows if r[0] == g]))
        print("combined", predict(model, rows))
    else:
        params = fit(list(source(a.paths, TRAIN)))
        print("selected", params["extended"], params["penalty"], len(params["weights"]))
        with a.model.open("x") as out:
            json.dump(params, out)
        load(a.model)
