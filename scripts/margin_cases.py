"""Stress-test scoring of the five pre-existing 158 positions, outside the trigger."""

import argparse
import json
from pathlib import Path

from junqi.models import margin as model
from junqi.search import margin
from scripts import margin_fit as fit
from scripts import margin_rows as rows


def run(weights):
    rows.ev.web.setup()
    base = rows.ev.web.player
    net = model.load(json.loads(weights.read_text()))
    cases = Path(__file__).resolve().parents[1] / "tests/price_views.json"
    for i, c in enumerate(json.loads(cases.read_text()), 1):
        offer = {
            "own": [0] * 30 + c["own"],
            "first": c["first"],
            "old": c["old"],
            "new": c["new"],
            "prefix": c["events"],
        }
        item = {"group": "cases", "game": i, "offer": offer}
        r = rows.build(item, force=True)
        v, q = rows.unpack(item)
        proposed = margin.propose(base.actor, v, q.old)
        a = net.predict(r["x"])
        b = margin.judge(base, net, v, q, seed=15904)
        print(
            i,
            len(v.history) + 1,
            "same proposal",
            proposed == q,
            "paired",
            round(a["paired"], 4),
            round(b["paired"], 4),
            "mlp",
            round(a["mlp"], 4),
            "raw",
            round(a["raw"], 4),
            "target",
            round(sum(fit.difference(r["labels"])) / margin.DRAWS, 4),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    run(**vars(p.parse_args()))
