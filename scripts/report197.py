"""Reconstruct the 194 changes and score single-opportunity vetoes by paired replay."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.models import gate_return
from junqi.search import gate_trade
from scripts import play197, rail194
from scripts.pairs197 import audit, games


def report(args):
    games.ev.web.setup()
    actor = rail194.Record().player.actor
    model = gate_return.Model.load(args.model)
    results = {label: Counter() for label in ("prior", "fit", "search", "protected")}
    controls = [
        r["score"] if not s else 1 - r["score"] for _, r, s, _ in play197.source(args)
    ]
    with args.prior.open() as prior, args.search.open() as search:
        for (job, _, _), left, right in zip(
            play197.jobs(args),
            map(json.loads, prior),
            map(json.loads, search),
            strict=True,
        ):
            for label, row, select in (
                ("prior", left, gate_trade.propose),
                ("search", right, gate_return.select),
            ):
                trial = audit(job, row, actor, select)
                if trial:
                    v, old, a = trial
                    # After a veto this match consumes its only opportunity and
                    # follows the unmodified reference for the rest of the game.
                    second, predicate = (
                        ("fit", model)
                        if label == "prior"
                        else ("protected", gate_trade.preserve_attack)
                    )
                    take = predicate(actor, v, old, a)
                    gain = row["score"] - row["base"]
                    results[label][gain] += 1
                    if take:
                        results[second][gain] += 1
                    print(
                        row["key"], row["k"] + 1, label, old, a.move, gain, second, take
                    )
    print("base", len(controls), sum(controls))
    for label, deltas in results.items():
        print(
            label,
            sum(deltas.values()),
            sum(controls) + sum(d * n for d, n in deltas.items()),
            deltas,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", choices=["192", "193", "first", "confirm"])
    p.add_argument("controls", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("search", type=Path)
    p.add_argument("--changes", type=Path)
    p.add_argument("--model", type=Path, default=Path("configs/gate197.json"))
    a = p.parse_args()
    a.mode = None
    report(a)
