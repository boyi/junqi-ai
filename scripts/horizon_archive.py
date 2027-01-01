"""Bind the public forks to labels that include the optional third defence."""

import argparse
import json
from pathlib import Path

from scripts import horizon_eval as analysis
from scripts import horizon_games as groups


def combine(archive, labels, first, alternatives, previous):
    for a, b, keep in (
        (archive, labels, groups.games.GROUPS["history"]),
        (first, alternatives, ("151",)),
    ):
        with a.open() as games, b.open() as targets:
            for g, r in zip(
                map(json.loads, games), map(json.loads, targets), strict=True
            ):
                if (g["group"], g["game"], g["score"]) != (
                    r["group"],
                    r["game"],
                    r["base"],
                ):
                    raise ValueError("inconsistent archive")
                if g["group"] in keep:
                    yield g, r
    yield from analysis.rows(previous)


def validate(part, rows):
    expected = groups.FRESH if part == "fresh" else groups.HISTORY
    for key, (g, r) in zip(groups.prev.schedule(expected), rows, strict=True):
        h, y = g["events"], g["score"]
        k, n, b, f = key
        if key != (g["group"], g["game"], g["board"], g["first"]) or (k, n, y) != (
            r["group"],
            r["game"],
            r["base"],
        ):
            raise ValueError("unexpected game schedule")
        result = groups.games.ev.arena.result
        if result(b, f, h) != y:
            raise ValueError("wrong control label")
        if "at" in r:
            t = r["at"]
            if (
                r["score"] not in (0, 0.5, 1)
                or h[t][0]
                or h[t][1:3] != r["offer"]["old"]
                or r["offer"]["old"] == r["offer"]["move"]
            ):
                raise ValueError("wrong alternative")
            if k in ("151", "151b", "151c", "152"):
                if (
                    r["suffix"][0][1:3] != r["offer"]["move"]
                    or result(b, f, h[:t] + r["suffix"]) != r["score"]
                ):
                    raise ValueError("wrong rescue label")
            elif "changed" not in r or "suffix" in r:
                raise ValueError("use 150 labels with third defence")
        yield g, r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("archive", "labels", "first", "alternatives", "previous", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    with a.output.open("x") as out:
        rows = combine(a.archive, a.labels, a.first, a.alternatives, a.previous)
        for row in validate("history", rows):
            print(json.dumps(row, separators=(",", ":")), file=out)
