"""Measure continuation-policy error on the same armies, after all choices are frozen.

Only this offline referee sees both halves. No scores or histories from it
are available to the live selector. We measure the natural physical orientation
to avoid changing the first response merely by swapping left and right.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.search.exchange211 import MODES
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import archive204, field211
from scripts.fresh198 import games, player


def removed(path):
    if not path or path[0][3] != 1:
        raise ValueError("expected an initial win")
    return len(path) > 1 and path[1][2] == path[0][2] and path[1][3] in (1, 3)


def outcome(matches, fast, real):
    label = "better" if real > 0 else "worse" if real < 0 else "same"
    prediction = "better" if fast > 0 else "worse" if fast < 0 else "same"
    matches[label + "|" + prediction] += 1


def diagnose(job, row, counts):
    key, b, f, h, y = job
    if row["key"] != list(key) or row["base"] != y:
        raise ValueError("misaligned row")
    if "ply" not in row:
        if any(name in row for name in MODES):
            raise ValueError("unaudited change")
        return
    k = row["ply"] - 1
    v = next(v for t, v, _ in archive204.decisions(b, f, h) if t == k)
    labels = ["base", *(m for m in MODES if m in row)]
    paths = [h[k:], *(row[m]["tail"] for m in labels[1:])]
    scores = [y, *(row[m]["score"] for m in labels[1:])]
    # All real continuations were selected and completed before this pass.
    sims = []
    for path, score in zip(paths, scores, strict=True):
        if games.ev.arena.result(b, f, h[:k] + path) != score:
            raise ValueError("invalid continuation")
        sim = Simulation(b, v.history)
        if sim.decision() != v:
            raise ValueError("different mover view")
        sim.move(tuple(path[0][1:3]))
        if sim.prefix[0] != tuple(path[0]):
            raise ValueError("different first combat")
        sims.append(sim)
    simulated = finish(player().actor, sims)
    first = counts["original"]
    first["n"] += 1
    first["score_equal"] += int(simulated[0] == y)
    if paths[0][0][3] == 1:
        first["won"] += 1
        a = removed(paths[0])
        z = removed(sims[0].prefix)
        first["real"] += int(a)
        first["fast"] += int(z)
        first["both"] += int(a and z)
        first["same_reply"] += int(tuple(paths[0][1]) == sims[0].prefix[1])
    for i, name in enumerate(labels[1:], 1):
        outcome(counts[name], simulated[i] - simulated[0], scores[i] - y)


def report(source, path):
    counts = {name: Counter() for name in ("original", *MODES)}
    with path.open() as stream:
        for job, row in zip(source, map(json.loads, stream), strict=True):
            diagnose(job, row, counts)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    games.ev.web.setup()
    print(
        json.dumps(report(field211.source(a.source, a.dev), a.results), sort_keys=True)
    )
