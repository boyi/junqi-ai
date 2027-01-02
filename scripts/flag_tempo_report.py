"""Recheck pairing and terminal scores, including misses that cost a win."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from junqi.search.flag_tempo import CROSS
from scripts import flag_tempo_trial as trial
from scripts.flag_location_rows import games, swap


def read(path):
    with path.open() as source:
        return list(map(json.loads, source))


def validate(job, row):
    g, r, m, flip = job
    b = swap(g["board"]) if flip else g["board"]
    if (
        row["key"] != g["key"]
        or tuple(row["new"]) != m
        or row["swapped"] != flip
        or row["hit"] != (b[m[1]] == -12)
    ):
        raise ValueError("mismatched branch")
    for label, move in (("old", r["old"]), ("probe", m)):
        suffix = row[label + "_line"]
        if (
            suffix[0][:3] != [0, *move]
            or games.ev.arena.result(b, g["key"][3], g["prefix"] + suffix) != row[label]
        ):
            raise ValueError("incorrect starting action or final score")


def methods(r):
    for mode in ("direct", "rollout"):
        if mode in r:
            yield mode, tuple(r[mode])
    if "switch" in r:
        for mode in ("layout", "replies"):
            if r[mode] > 0.5:
                yield mode, tuple(r["switch"])


def totals(jobs, rows):
    results = {}
    for job, row in zip(jobs, rows, strict=True):
        validate(job, row)
        _, r, m, flip = job
        for mode, choice in methods(r):
            if m != choice:
                continue
            key = mode, flip
            value = results.setdefault(key, Counter())
            value["n"] += 1
            value["hit"] += int(row["hit"])
            change = row["probe"] - row["old"]
            value["points"] += change
            value["better" if change > 0 else "worse" if change < 0 else "same"] += 1
    for mode, flip in results:
        if not flip and results[mode, False]["n"] != results[mode, True]["n"]:
            raise ValueError("unpaired stress worlds")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("games", "baseline", "choices", "trials"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    base = read(a.baseline)
    decisions = read(a.choices)
    print(
        "opportunities",
        len(base),
        "switches",
        sum(tuple(r["old"]) in CROSS for r in base),
    )
    for label, items in (
        ("declined", decisions),
        ("direct", [r for r in decisions if "direct" in r]),
    ):
        if items:
            print(
                label,
                len(items),
                "median ms",
                *[
                    round(median(r["seconds"][i] for r in items) * 1000, 3)
                    for i in (0, 1)
                ],
            )
    jobs = trial.jobs(a.games, a.baseline, a.choices)
    for key, value in sorted(totals(jobs, read(a.trials)).items()):
        print(*key, dict(value))
