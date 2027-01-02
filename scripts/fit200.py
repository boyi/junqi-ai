"""Fit from archived 140 self-play only. Check full opening provenance and scores."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from junqi.models.axis_value import fit
from scripts import outlast_report as archive
from scripts.paired200 import games, schedule

FILES = (
    "163/base",
    "163/confirm",
    "164/base",
    "165/base",
    "166/base",
    "167/base",
    "167/extra",
    "168/base",
    "169/base",
    "170/base",
    "171/base",
    "172/base",
    "173/base",
    "175/base",
    "177/control",
    "178/base",
    "179/base",
    "180/base",
    "181/base",
)


def history(d, excluded):
    seen = set()
    for item in FILES:
        name, kind = item.split("/")
        group = name + ("b" if kind in ("extra", "confirm") else "")
        halves = set()
        with (d / item).open() as src:
            for job, r in zip(
                archive.schedule((group,)), map(json.loads, src), strict=True
            ):
                _, _, b, f = job
                if (
                    job != (r["group"], r["game"], r["board"], r["first"])
                    or games.ev.arena.result(b, f, r["events"]) != r["score"]
                ):
                    raise ValueError("mismatched reference game")
                a = archive.check.layout(b)
                if a & excluded or a & seen:
                    raise ValueError("reused reference layouts")
                halves.update(a)
                yield b[30:], games.flip(b)[30:], f, r["score"]
        if len(halves) != 3 * archive.SCHEDULE[group][1]:
            raise ValueError("wrong half count")
        seen.update(halves)


def describe(records):
    wings = Counter()
    for a, b, f, y in records:
        for arm, z in ((a, y), (b, 1 - y)):
            loc = arm.index(12)
            wings[loc, "n"] += 1
            wings[loc, "score"] += z
    print(wings)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archives", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    excluded = {k for _, b in schedule() for k in archive.check.layout(b)}
    records = list(history(a.archives, excluded))
    if len(records) != 4544:
        raise ValueError("missing matches")
    describe(records)
    candidate = fit(records)
    with a.output.open("x") as out:
        json.dump(asdict(candidate), out, allow_nan=False)
        out.write("\n")
