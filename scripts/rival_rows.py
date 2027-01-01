"""Build supervised rows in fixed formation splits using only the pre-reply prefix."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup
from junqi.models import rival
from junqi.search.evidence import Evidence
from scripts import active_eval as ev
from scripts.timing_report import layout

SPLITS = {
    "train": ("138b", "139", "139b", "138", "137", "136", "140", "140b"),
    "dev": ("141", "141b"),
    "held": ("142", "143", "143b"),
    "late": ("144", "144b", "145"),
    "new": ("147",),
    "fresh": ("148",),
}


def records(source, parts):
    seen = {}
    ids = set()
    counts = Counter()
    with source.open() as f:
        for r in map(json.loads, f):
            g = r["group"]
            split = next(s for s, groups in SPLITS.items() if g in groups)
            k = g, r["game"]
            if k in ids:
                raise ValueError("repeated control")
            ids.add(k)
            for army in layout(r["board"]):
                if seen.setdefault(army, split) != split:
                    raise ValueError("formation overlap between splits")
            if split in parts:
                counts[split] += 1
                yield split, r
    if set(counts) != set(parts):
        raise ValueError("missing requested split")
    print("games", dict(counts), flush=True)


def rows(item):
    split, r = item
    b, h = r["board"], r["events"]
    if ev.arena.result(b, r["first"], h) != r["score"]:
        raise ValueError("wrong final score")
    m = Memory(private_setup(b, 0), 0, r["first"])
    data = []
    for t, event in enumerate(h):
        if t and event[0]:
            actions, x = rival.encode(
                ev.web.player.actor.search, m.board, m.history, m.quiet
            )
            # Only the labels see the next event and the referee's opening.
            i, j = event[1:3]
            y = actions.index((i, j))
            rank = -b[Evidence(m.history).at[i]]
            if not 1 <= rank <= 10 or x[y, 45 + rank] <= 0:
                raise ValueError("infeasible label")
            data.append(
                (
                    [t, len(actions), y, rank - 1, h[t - 1][3], event[3]],
                    x.numpy(),
                    actions,
                )
            )
        m.push(event)
    if not data:
        raise ValueError("no response example")
    meta, x, a = zip(*data, strict=True)
    return (
        split,
        r["group"],
        r["game"],
        np.array(meta, dtype=np.int32),
        np.concatenate(x),
        np.concatenate(a).astype(np.int16),
    )


def run(source, folder, parts, workers):
    tables = {s: [] for s in parts}
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for i, (s, g, n, m, x, a) in enumerate(
            pool.map(rows, records(source, parts), chunksize=4), 1
        ):
            tables[s].append(((g, n), m, x, a))
            if i % 128 == 0:
                print(i, flush=True)
    for s, items in tables.items():
        keys, meta, x, a = zip(*items, strict=True)
        data = {"games": list(keys), "lengths": list(map(len, meta))}
        for name, arr in zip(("meta", "x", "actions"), (meta, x, a), strict=True):
            data[name] = torch.from_numpy(np.concatenate(arr))
        print(s, len(keys), len(data["meta"]), len(data["x"]), flush=True)
        with (folder / f"{s}.pt").open("xb") as out:
            torch.save(data, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(SPLITS))
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
