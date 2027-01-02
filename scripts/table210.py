"""Produce independent inputs and outcome columns with matching archive keys."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.models import pace210
from scripts import roll209, table209
from scripts.fresh198 import games, player


@torch.no_grad()
def features(row):
    return pace210.encode(player().actor, roll209.unpack(row))


def targets(result):
    hit, quiet = result["paths"]
    x, y = result["speed"]
    if not (-1 <= x <= 1 and -1 <= y <= 1) or result["hit"] not in (0, 1):
        raise ValueError("invalid outcome")
    values = table209.targets([hit, quiet] * 4)
    values[-1] = (x - y) / 2
    return values


def merge(rows, actual, inputs):
    table = []
    for row, result, x in zip(rows, actual, inputs, strict=True):
        key = row["game"], row["seat"]
        if key != (result["game"], result["seat"]):
            raise ValueError("mismatched decisions")
        table.append(
            (
                row["group"],
                key,
                result["hit"],
                x,
                targets(result),
                table209.targets(row["paths"]),
            )
        )
    groups, keys, old, x, y, synth = map(np.asarray, zip(*table, strict=True))
    if (
        len(groups) != 8105
        or x.shape != (len(groups), pace210.WIDTH)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("incomplete training table")
    return {
        "group": groups,
        "keys": keys,
        "old": old,
        "x": x.astype("f"),
        "y": y.astype("f"),
        "synth": synth.astype("f"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    records = list(table209.read(a.rows))
    with (
        a.scores.open() as outcomes,
        ProcessPoolExecutor(a.workers, initializer=games.ev.web.setup) as pool,
    ):
        computed = []
        for n, x in enumerate(pool.map(features, records, chunksize=32), 1):
            computed.append(x)
            if n % 512 == 0:
                print(n, flush=True)
        table = merge(records, map(json.loads, outcomes), computed)
    with a.table.open("xb") as target:
        np.savez(target, **table)
    print(n, table["x"].shape, flush=True)
