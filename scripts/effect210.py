"""Recompute every opportunity, pairing, terminal and group-level comparison."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from junqi.envs.game import private_setup
from junqi.search.timing210 import MODES, State, free
from scripts import duel210, field210
from scripts.fresh198 import games, player
from scripts.last192 import ending

NAMES = ("base", *MODES)


def lines(job, row, pool):
    key, b, first, h, y = job
    if (
        row["key"] != list(key)
        or row["base"] != y
        or row["offers"] != json.loads(json.dumps(duel210.offers(pool)))
    ):
        raise ValueError("bad control or offer replay")
    paths = {"base": h}
    for mode in MODES:
        data = row[mode]
        accepted = {k: d for k, d in pool.items() if d.qualifies(mode)}
        if data["ran"] != bool(accepted):
            raise ValueError("wrong replay flag")
        changed = False
        if "ply" in data:
            k = data["ply"] - 1
            if k not in accepted or not 0 <= data["profiles"] <= 2 or h[k][0]:
                raise ValueError("invalid trigger")
            d = accepted[k]
            changed = d.use(mode)
            if changed:
                tail = data.get("tail")
                if (
                    not tail
                    or tuple(tail[0][1:3]) != d.move
                    or h[k][1:3] == tail[0][1:3]
                ):
                    raise ValueError("wrong first change")
                line = h[:k] + tail
                if (
                    games.ev.arena.result(b, first, line) != data["score"]
                    or ending(b, first, line) != data["end"]
                ):
                    raise ValueError("wrong score or ending")
                paths[mode] = line
        elif "profiles" in data:
            raise ValueError("orphan profiles")
        if not changed:
            if data["score"] != y or "tail" in data or "end" in data:
                raise ValueError("not the original path")
            paths[mode] = h
    if row["prior"].get("ply") != row["filtered"].get("ply"):
        raise ValueError("filter inspected a different proposal")
    if paths["filtered"] not in (h, paths["prior"]):
        raise ValueError("unexpected filtering result")
    return paths


def check_skipped(job, row, pool):
    """A candidate before a recorded fork may be skipped only for an active plan."""
    skipped = {
        k
        for mode in MODES
        for k, d in pool.items()
        if d.qualifies(mode) and k + 1 < row[mode].get("ply", len(job[3]) + 1)
    }
    if not skipped:
        return
    _, b, first, h, _ = job
    stop = max(skipped)
    own = private_setup(b, 0)
    pending = None
    for k, event in enumerate(h[: stop + 1]):
        if event[0]:
            continue
        raw, post = player().step(own, 0, first, h[:k], pending)
        if tuple(raw) != tuple(event[1:3]):
            raise ValueError("control replay changed")
        if k in skipped and free(pending) and isinstance(post, State) and free(post):
            raise ValueError("unexplained skipped opportunity")
        pending = post


def rows(source, path, nets):
    with path.open() as stream:
        for job, row in zip(source, map(json.loads, stream), strict=True):
            pool = duel210.screen(job, nets)
            paths = lines(job, row, pool)
            check_skipped(job, row, pool)
            yield job, row, paths


def statistics(boards):
    if not boards or any(
        set(r) != set(product(range(2), repeat=2)) for r in boards.values()
    ):
        raise ValueError("missing a seat")
    table = np.array([list(r.values()) for r in boards.values()])
    rng = np.random.default_rng(210)
    sample = rng.integers(len(boards), size=(10000, len(boards)))
    result = {}
    for i, j in [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)]:
        diffs = table[:, :, i] - table[:, :, j]
        blocks = diffs.mean(axis=1)
        lo, hi = np.quantile(blocks[sample].mean(axis=1), [0.025, 0.975])
        result[NAMES[i] + "-" + NAMES[j]] = [
            int((diffs > 0).sum()),
            int((diffs < 0).sum()),
            int((blocks != 0).sum()),
            *[round(float(v) * 100, 3) for v in (blocks.mean(), lo, hi)],
        ]
    return result


def report(source, path, nets, dev):
    boards = defaultdict(dict)
    stats = {m: Counter() for m in NAMES}
    for job, row, paths in rows(source, path, nets):
        (n, f, seat), _, first, h, y = job
        if (f, seat) in boards[n] or first != (f ^ seat):
            raise ValueError("invalid perspective")
        boards[n][f, seat] = [y, *[row[m]["score"] for m in MODES]]
        stats["base"][str(y)] += 1
        for m in MODES:
            data = row[m]
            c = stats[m]
            c[str(data["score"])] += 1
            c["runs"] += int(data["ran"])
            if "ply" not in data:
                continue
            c["triggers"] += 1
            c["profiles"] += data["profiles"]
            c["varied"] += int(data["profiles"] > 0)
            offer = next(d for d in row["offers"] if d["ply"] == data["ply"])
            if paths[m] == h:
                c["protected" if offer["protected"] else "filtered"] += 1
            else:
                c["changes"] += 1
                c["attacks"] += int(offer["attack"])
                c["active_profiles"] += data["profiles"]
            if data["score"] != y:
                print(
                    m,
                    job[0],
                    data["ply"],
                    y,
                    data["score"],
                    offer["move"],
                    data["end"],
                    flush=True,
                )
    if sorted(boards) != list(range(1, 37 if dev else 73)):
        raise ValueError("incomplete board numbers")
    packs = [
        statistics({n: b for n, b in boards.items() if i <= n < i + 36})
        for i in range(1, len(boards) + 1, 36)
    ]
    return {"counts": stats, "batches": packs, "overall": statistics(boards)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    nets = duel210.weights(a.old, a.new)
    games.ev.web.setup()
    src = field210.source(a.source, a.dev)
    print(json.dumps(report(src, a.result, nets, a.dev), sort_keys=True))
