"""Measure loss of decision overlap *before* any continuation is chosen."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import continuation_games as games
from scripts import regroup_games as fast


def difference(a, b):
    for t, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            if x[0] != y[0] or x[1:3] == y[1:3]:
                raise ValueError("incompatible trajectories")
            return ("us" if x[0] == 0 else "opponent"), t
    return ("same" if len(a) == len(b) else "one stopped"), min(len(a), len(b))


def audit(source, trajectories, repeats):
    jobs = list(games.schedule(source, repeats))
    with trajectories.open() as f:
        strong = list(map(json.loads, f))
    if [(r["n"], tuple(r["families"]), r["board"], r["first"]) for r in strong] != jobs:
        raise ValueError("wrong selection")
    want = {j[0] for j in jobs}
    with source.open() as f:
        original = {r["n"]: r for r in map(json.loads, f) if r["n"] in want}
    fast.arena.setup()
    counts = Counter()
    overlap = Counter()
    for start in range(0, len(strong), 32):
        batch = strong[start : start + 32]
        group = [(r["n"], r["families"], r["board"]) for r in batch]
        arms = fast.play(group, 0)
        for i, r in enumerate(batch):
            first = r["first"]
            a, _, d = arms[2 * i + first]
            archive = next(e for e in original[r["n"]]["cases"] if e["first"] == first)
            if d is None or any(
                json.loads(json.dumps(d[k])) != archive[k] for k in ("t", "moves", "x")
            ):
                raise ValueError("fast screen changed")
            who, t = difference(a["events"][: d["t"]], r["prefix"])
            e = r["case"]
            counts[(who, bool(e))] += 1
            if who in ("us", "opponent"):
                overlap["first four plies"] += int(t < 4)
                overlap["opening move"] += int(t == 0)
            if e and who == "same":
                overlap["same prefix"] += 1
                overlap["same choices"] += int(archive["moves"] == e["moves"])
                overlap["same features"] += int(archive["x"] == e["x"])
    print("first difference, offered", sorted(counts.items()))
    print("overlap", dict(overlap))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("trajectories", type=Path)
    p.add_argument("--repeats", type=int, default=5)
    audit(**vars(p.parse_args()))
