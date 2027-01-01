"""Audit the tactical proxy against the first real reply in old search games."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from junqi.models import margin as model
from junqi.search import margin
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import margin_gamescore as gamescore
from scripts import margin_rows as rows


def certain(v, m):
    """The weakest compatible identity wins and survives even our best recapture."""
    g = Guard(v, Evidence(v.history))
    weakest = {
        k: {min(rs): 1}
        for k, rs in g.known.items()
        if k >= 30 and v.moved[k] and max(rs) <= 9
    }
    return margin.exposed(g, weakest, m) > 0


def run(weights, source, paths):
    net = model.load(json.loads(weights.read_text()))
    games = rows.scan.controls(paths, False)
    totals = defaultdict(Counter)
    with source.open() as src:
        for g, r in zip(games, map(json.loads, src), strict=True):
            if (g["group"], g["game"]) != (r["group"], r["game"]):
                raise ValueError("wrong game")
            if not r["offer"]:
                continue
            v, q = rows.unpack(r)
            t = len(v.history)
            if (
                r["offer"]["prefix"] != g["events"][:t]
                or r["offer"]["old"] != g["events"][t][1:3]
            ):
                raise ValueError("wrong fork")
            take = net.predict(r["x"])["paired"] > model.MARGIN
            danger = certain(v, q.old)
            loss = gamescore.lost(v, g["events"][t : t + 3])
            phase = "fit" if r["group"] in rows.scan.schedule.data.FIT else "later"
            for tag in ["all", "selected"] if take else ["all"]:
                counts = totals[phase, tag]
                counts["n"] += 1
                counts["lost"] += loss
                counts["certain"] += danger
                counts["certain_lost"] += loss and danger
                counts["certain_removed"] += danger and not certain(v, q.new)
                counts["certain_new"] += not danger and certain(v, q.new)
    for key, c in totals.items():
        print(*key, dict(c))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    run(**vars(p.parse_args()))
