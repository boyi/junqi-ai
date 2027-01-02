"""Pair scores by board, distinguish unstable search moves from unstable offers."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

from scripts import duel208, fresh205, scan208
from scripts.fresh198 import games
from scripts.last192 import ending


def source(path, cohort):
    if cohort == "history":
        return fresh205.read(path)
    if cohort not in ("dev", "new"):
        raise ValueError("unknown cohort")
    return scan208.source(path, cohort == "dev")


def lines(job, record, result):
    key, b, f, h, y = job
    if result["key"] != list(key) or result["base"] != y:
        raise ValueError("wrong pairing")
    survey = list(duel208.survey(job, record))
    out = {"base": h}
    for name, n in (("one", 1), ("five", 5)):
        offers = {r["ply"]: duel208.panel_at(r, n).offer() for r in survey}
        data = result[name]
        if data["screen"] != any(offers.values()):
            raise ValueError("incorrect screening")
        if "ply" not in data:
            if data["score"] != y or "tail" in data:
                raise ValueError("unexplained score")
            out[name] = h
            continue
        k = data["ply"] - 1
        if not 0 <= k < len(h) or not data["tail"]:
            raise ValueError("bad fork")
        line = h[:k] + data["tail"]
        if (
            not 0 <= data["profiles"] <= data["boards"] <= 2
            or data["old"] != h[k][1:3]
            or data["move"] != line[k][1:3]
            or data["move"] == data["old"]
            or tuple(data["move"]) != offers.get(k + 1)
            or games.ev.arena.result(b, f, line) != data["score"]
            or ending(b, f, line) != data["end"]
        ):
            raise ValueError("unverified continuation")
        out[name] = line
    return out


def stability(row, counts):
    choices = list(map(tuple, row["ballots"]))
    counts["panels"] += 1
    counts["unstable"] += int(len(set(choices)) > 1)
    counts["pairs_different"] += sum(a != b for a, b in combinations(choices, 2))
    counts["safe_hit"] += int(bool(row["approved"]))
    for name, n in (("one", 1), ("five", 5)):
        a, b = (duel208.panel_at(row, n, offset) for offset in (0, 5))
        counts[name + "_raw_diff"] += int(
            duel208.policy.majority(a.ballots) != duel208.policy.majority(b.ballots)
        )
        x, y = a.offer(), b.offer()
        counts[name + "_either"] += int(bool(x or y))
        counts[name + "_both"] += int(bool(x and x == y))
        counts[name + "_diff"] += int(x != y)
        counts[name + "_first"] += int(bool(x))


def effect(boards):
    if not boards or any(
        set(rows) != set(product((0, 1), repeat=2)) for rows in boards.values()
    ):
        raise ValueError("incomplete block")
    block = np.array([list(rows.values()) for rows in boards.values()])
    means = block.mean(axis=1)
    rng = np.random.default_rng(208)
    samples = rng.integers(len(means), size=(10000, len(means)))
    report = {}
    for i, j, name in ((1, 0, "one-base"), (2, 0, "five-base"), (2, 1, "five-one")):
        diff = means[:, i] - means[:, j]
        lo, hi = np.quantile(diff[samples].mean(axis=1), [0.025, 0.975])
        pairs = block[:, :, i] - block[:, :, j]
        report[name] = [
            int((pairs > 0).sum()),
            int((pairs < 0).sum()),
            int((diff != 0).sum()),
            *[round(float(x) * 100, 3) for x in (diff.mean(), lo, hi)],
        ]
    return report


def report(jobs, trace, results):
    counts = Counter()
    boards = defaultdict(dict)
    with results.open() as stream:
        pairs = duel208.pairs(jobs, trace)
        for (job, record), result in zip(pairs, map(json.loads, stream), strict=True):
            (number, first, seat), b, f, h, y = job
            if (first, seat) in boards[number] or f != first ^ seat:
                raise ValueError("duplicate or rotated job")
            paths = lines(job, record, result)
            for row in record["rows"]:
                stability(row, counts)
            scores = [y]
            counts["views"] += 1
            counts["different_lines"] += int(paths["one"] != paths["five"])
            for name in ("one", "five"):
                data = result[name]
                z = data["score"]
                scores.append(z)
                counts[f"{name}_score_{z}"] += 1
                counts[name + "_screen"] += int(data["screen"])
                if "ply" not in data:
                    continue
                counts[name + "_played"] += 1
                counts[name + "_boards"] += data["boards"]
                counts[name + "_profiles"] += data["profiles"]
                counts[name + "_live_tests"] += int(data["profiles"] > 0)
                print(
                    name,
                    job[0],
                    data["ply"],
                    data["old"],
                    data["move"],
                    y,
                    z,
                    ending(b, f, h),
                    data["end"],
                    data["profiles"],
                )
            boards[number][first, seat] = scores
    return {"blocks": len(boards), "counts": counts, "changes": effect(boards)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cohort", choices=("dev", "history", "new"))
    p.add_argument("path", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            report(source(args.path, args.cohort), args.trace, args.results),
            sort_keys=True,
        )
    )
