"""Build quiet afterstates and terminal counterfactuals from verified 140 controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.search import price
from scripts import column_eval as trial

FIT = trial.data.archive.HISTORY
TEST = ("158",)
HISTORY = (
    trial.data.old.HISTORY
    + trial.data.old.NEW
    + trial.data.old.EXTRA
    + trial.data.FRESH
)
VALID = HISTORY[len(FIT) :]


def layouts():
    archive = trial.data.archive
    if not FIT or not VALID or FIT + VALID != HISTORY:
        raise ValueError("bad split")
    parts = []
    for groups in (archive.games.GROUPS["train"], FIT, VALID, TEST):
        keys = {
            x
            for _, _, b, _ in archive.prev.schedule(groups)
            for x in archive.prev.check.layout(b)
        }
        if len(keys) != 3 * sum(archive.prev.SCHEDULE[g][1] for g in groups):
            raise ValueError("duplicate layout")
        parts.append(keys)
    archive.prev.check.separate(*parts)
    return list(map(len, parts))


def historical(paths, archive):
    if len(paths) != 8:
        raise ValueError("expected eight control files")
    for games, key in (
        (trial.data.source(paths[:7], False), "history"),
        (trial.data.source(paths[7:], True), "held"),
    ):
        with (archive / key).open() as stream:
            yield from zip(games, map(json.loads, stream), strict=True)


def record(item):
    g, row = item
    tag, n, b, f, h, y = (
        g[k] for k in ("group", "game", "board", "first", "events", "score")
    )
    if (tag, n, y) != (row["group"], row["game"], row["base"]):
        raise ValueError("different controls")
    x = trial.chosen(row, "wide")
    t = x["at"] if x else -1
    mem = Memory(private_setup(b, 0), 0, f)
    positions = []
    pair = None
    for ply, e in enumerate(h):
        if ply == t or (ply >= 8 and e[0] == 0 and not e[3]):
            v = mem.decision()
            m = tuple(e[1:3])
            state = price.features(v, m)
            positions.append(state)
            if ply == t:
                _, a, z, _ = x["steps"][0]
                if m != tuple(a) or m == tuple(z):
                    raise ValueError("mismatched fork")
                other = price.features(v, tuple(z))
                # A label must be the first-only ablation, never a later intervention.
                tail = x["solo"] if x["solo"] is not None else x["suffix"]
                if (
                    tail[0][:4] != [0, *z, 0]
                    or (
                        x["solo"] is None
                        and any(old != new for _, old, new, _ in x["steps"][1:])
                    )
                    or trial.ev.arena.result(b, f, h[:t] + tail) != x["single"]
                ):
                    raise ValueError("unverified counterfactual")
                pair = {
                    "ply": t,
                    "old": a,
                    "new": z,
                    "x": [state, other],
                    "score": x["single"],
                }
        mem.push(e)
    if bool(pair) != bool(x):
        raise ValueError("missing decision")
    return {"group": tag, "game": n, "base": y, "states": positions, "pair": pair}


def run(output, archive, paths, workers):
    print("layouts", layouts(), flush=True)
    with output.open("x") as file, ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(
            pool.map(record, historical(paths, archive), chunksize=12), 1
        ):
            print(json.dumps(r, separators=(",", ":")), file=file)
            if i % 128 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
