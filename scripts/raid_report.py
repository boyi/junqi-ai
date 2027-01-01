"""Distinguish saved officers from won games, and check the nine retained cases."""

import argparse
import json
from pathlib import Path

from junqi.search import raid_cost as raid
from scripts import raid_stress as stress
from scripts.outlast_report import SCHEDULE
from scripts.raid_eval import report


def group(source, tag):
    with source.open() as f:
        items = list(map(json.loads, f))
    count = 4 * SCHEDULE[tag][1]
    if [(r["group"], r["game"]) for r in items] != [(tag, i + 1) for i in range(count)]:
        raise ValueError("missing or misordered games")
    return items


def outcomes(items):
    for mode in ("always", *raid.MODES):
        saved = [
            x
            for x in items
            if x.get("either") == [True, False]
            and (mode == "always" or x["take"][mode])
        ]
        gains = [x for x in saved if x["other"] > x["base"]]
        losses = [x for x in saved if x["other"] < x["base"]]
        print(
            mode,
            "saved",
            len(saved),
            "higher",
            len(gains),
            "lower",
            len(losses),
            [(x["group"], x["game"]) for x in losses],
        )


def check(data, lines):
    by_key = {(r["group"], r["game"]): r for r in data}
    trials = list(stress.cases())
    keys = [(r["group"], r["game"]) for r in trials]
    indices = [[g, n, i] for g, n in keys for i in range(stress.COUNT)]
    if [a[:3] for a in lines] != indices:
        raise ValueError("missing, duplicated or misordered draw")
    for g, n in keys:
        source = by_key[g, n]
        pairs = [(x, y) for tag, game, _, x, y in lines if (tag, game) == (g, n)]
        for pair in pairs:
            if any(
                y not in (0, 0.5, 1) or type(lost) is not bool or t <= 0
                for y, lost, t in pair
            ):
                raise ValueError("invalid arm")
        diff = [y[0] - x[0] for x, y in pairs]
        lost = [sum(a[k][1] for a in pairs) for k in (0, 1)]
        print(
            g,
            n,
            "original",
            source["other"] - source["base"],
            "take",
            [k for k, b in source["take"].items() if b],
            "rescue delta",
            sum(diff),
            "higher/lower",
            sum(d > 0 for d in diff),
            sum(d < 0 for d in diff),
            "lost",
            lost,
        )


def run(a, b, c, draws):
    data = group(a, "158") + group(b, "159")
    report(data)
    outcomes(data)
    print("new games")
    outcomes(group(c, "160"))
    with draws.open() as f:
        check(data, list(map(json.loads, f)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("a", "b", "c", "draws"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
