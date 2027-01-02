"""Exploratory rescan for already identified engineers, including later exchanges."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.models import gate_return
from junqi.search import gate_trade
from scripts import exit195, pairs197, rail194, strike_rows
from scripts.pairs197 import games


def source(d, paths):
    for group, path in zip(
        (
            *strike_rows.SPLITS["train"],
            *strike_rows.SPLITS["past"],
            "178",
            "179",
            "180",
            "181",
            "182",
        ),
        paths,
        strict=True,
    ):
        for r in games.stream(path):
            if r["group"] != group:
                raise ValueError("different group")
            for s in (0, 1):
                yield (group, r["game"], s), r, False, True
    for batch, controls, changes in (
        ("192", d / "192/games", d / "194/rp"),
        ("193", d / "193/control", d / "194/rs"),
    ):
        for i, r, s, rival in exit195.earlier(controls, changes, batch):
            yield (batch, i, s), r, True, rival
    for name, file in (("first", "control"), ("confirm", "confirm")):
        for i, r, s, rival in exit195.both(d / "195" / file, name == "confirm"):
            yield (name, i, s), r, True, rival


def run(job):
    key, r, modern, rival = job
    seat = key[2]
    b, f, h = games.orient(r["board"], r["first"], r["events"], seat)
    mem = Memory(private_setup(b, 0), 0, f)
    for k, e in enumerate(h):
        if (
            e[0] == 0
            and mem.board[e[2]] == -13
            and gate_trade.confirmed(mem.decision(), tuple(e[1:3]))
        ):

            def legacy():
                return games.ev.web.player

            def newer():
                return rail194.Record().player

            y = 1 - r["score"] if seat else r["score"]
            return pairs197.compare(
                (key, b, f, h, y, k),
                newer if modern else legacy,
                legacy if rival else newer,
                selector=gate_return.identified,
            )
        mem.push(e)
    return {"key": key}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, run, source(a.directory, a.paths))
    with a.output.open() as f:
        for i, r in enumerate(map(json.loads, f), 1):
            if "screen" in r:
                print(r["key"], r["screen"] + 1, r.get("take"), r["base"], r["score"])
        print("perspectives", i)
