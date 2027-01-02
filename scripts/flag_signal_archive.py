"""Transfer the frozen estimator to archived search games with two other opponents."""

import argparse
import json
from pathlib import Path

from scripts import flag_location_rows as data
from scripts import save_trial
from scripts.flag_signal_rows import opportunity


def inputs(args):
    for g in save_trial.archive(args.held):
        if g["group"] not in data.HOLD:
            raise ValueError("expected 140 held-out games")
        yield g
    for p, c, prev in (
        (args.rival, args.old, args.previous),
        (args.base, args.dev, None),
        (args.confirm, args.selected, None),
    ):
        yield from save_trial.controls(p, c, prev)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    for arg in ("rival", "previous", "old", "base", "dev", "confirm", "selected"):
        p.add_argument(arg, type=Path)
    p.add_argument("held", type=Path, nargs=len(data.HOLD))
    a = p.parse_args()
    with a.output.open("x") as out:
        for g in inputs(a):
            r = dict(
                g,
                key=["archive", g["group"], g["game"], g["first"], g["side"]],
            )
            if opportunity(r):
                print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
