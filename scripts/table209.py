"""Extract only pre-move features. Keep the target and split identifiers separate."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.models.delta209 import encode
from scripts.fresh198 import games, player
from scripts.roll209 import unpack


def targets(paths):
    if len(paths) != 8:
        raise ValueError("four matched worlds required")
    values = []
    for a, b in zip(paths[::2], paths[1::2], strict=True):
        for z in (a, b):
            if (
                z[0] not in (0, 0.5, 1)
                or z[2] not in (0, 1)
                or z[3] < 1
                or z[4] not in ("blocked", "flag", "quiet")
                or (z[4] == "quiet") != (z[0] == 0.5)
            ):
                raise ValueError("invalid terminal record")
        if a[1] not in (1, 2, 3) or b[1] != 0:
            raise ValueError("incorrect branch order")

        def quick(z):
            return (2 * z[0] - 1) * int(z[3] <= 12 and z[4] == "flag")

        values.append(
            [
                a[0] - b[0],
                a[0],
                b[0],
                int(a[1] == 2),
                a[2],
                b[2],
                (quick(a) - quick(b)) / 2,
            ]
        )
    return np.mean(values, axis=0)


def features(row):
    pair = unpack(row)
    x = encode(player().actor, pair)
    return row["group"], x, targets(row["paths"])


def read(path):
    seen = set()
    groups = set()
    with path.open() as stream:
        for row in map(json.loads, stream):
            key = row["game"], row["seat"]
            if key in seen or key[1] not in (0, 1):
                raise ValueError("duplicate or invalid seat")
            seen.add(key)
            groups.add(row["group"])
            yield row
    if groups != set(range(19)):
        raise ValueError("incomplete archive groups")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=games.ev.web.setup) as pool:
        examples = list(pool.map(features, read(args.rows), chunksize=32))
    ids, x, y = map(np.asarray, zip(*examples, strict=True))
    with args.out.open("xb") as stream:
        np.savez(stream, group=ids, x=x.astype("float32"), y=y.astype("float32"))
    print(x.shape, y.shape, np.bincount(ids), flush=True)
