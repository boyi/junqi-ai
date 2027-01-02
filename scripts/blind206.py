"""A new random sample of compatible full openings, conditional on move 125."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from junqi.search.census206 import Census
from scripts import check206, study205
from scripts.fresh198 import games

SEED = 4508206


def schedule():
    old = list(study205.schedule())
    seen = {tuple(b) for _, b, _, _ in old}
    _, b, f, h = old[0]
    v = study205.view(b, f, h)
    c = Census(v, ())
    if c.total < len(seen) + 96:
        raise ValueError("too few distinct formations")
    rng = Random(SEED)
    used = set()
    print("full", c.total, flush=True)
    for i in range(96):
        while True:
            idx = rng.randrange(c.total)
            if idx in used:
                continue
            a = c.army((), idx)
            used.add(idx)
            if tuple(a) not in seen:
                seen.add(tuple(a))
                break
        yield ("other", i + 1), a, f, h


def run(job):
    key, b, f, h = job
    baseline = study205.run(job, ("base", "vacant"))
    ref = baseline["results"]["vacant"]
    ctrl = (key, b, f, h + ref["tail"], ref["score"])
    hits = check206.inspect(ctrl, Counter())
    branches = check206.trial((ctrl, hits)) if hits else {}
    return {"reference": baseline, "branches": branches}


def report(path):
    stats = {m: Counter() for m in ("base", "vacant", "race", "both")}
    pairs = Counter()
    previous = {study205.position(b, f, h) for _, b, f, h in study205.schedule()}
    live = set()
    improved = set()
    with path.open() as stream:
        for (key, b, f, h), row in zip(
            schedule(), map(json.loads, stream), strict=True
        ):
            position = study205.position(b, f, h)
            live.add(position)
            ref, branches = row["reference"], row["branches"]
            if list(key) != ref["key"] or (branches and list(key) != branches["key"]):
                raise ValueError("wrong pairing")
            if branches and ref["results"]["vacant"]["score"] != branches["base"]:
                raise ValueError("wrong 205 score")
            ys = []
            for mode, bucket in stats.items():
                if mode in ("race", "both") and mode in branches:
                    fork = branches[mode]
                    line = (h + ref["results"]["vacant"]["tail"])[
                        : fork["ply"] - 1
                    ] + fork["tail"]
                else:
                    fork = ref["results"].get(mode, ref["results"]["vacant"])
                    line = h + fork["tail"]
                y = games.ev.arena.result(b, f, line)
                if y != fork["score"] or study205.ending(b, f, line) != fork["ending"]:
                    raise ValueError("wrong outcome")
                bucket[y] += 1
                ys.append(y)
            pairs[tuple(ys[1:])] += 1
            if ys[3] > ys[1]:
                improved.add(position)
    print("overlap", len(previous & live), "new improvements", len(improved - previous))
    print(len(live), stats, pairs)
    return len(live), stats, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        games.write(args.out, args.workers, run, list(schedule()))
    report(args.out)
