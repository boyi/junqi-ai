"""Replay both initiatives for every changed selection after the concentration penalty."""

import argparse
from pathlib import Path

from scripts import lineup_balance as balance
from scripts import lineup_fit as fit
from scripts import lineup_match as match
from scripts import reexposure_games as games


def jobs(model, adjusted):
    raw = match.slates(match.SEED, match.COUNT, "test")
    for (i, _, _, b, j), slate in zip(match.matched(adjusted), raw, strict=True):
        if j != match.pick(model, slate):
            for f in (0, 1):
                yield match.GROUP, 2 * i + 1 + f, b, f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("price", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    model = fit.load(a.model)
    adjusted = balance.load(model, a.price)
    selected = list(jobs(model, adjusted))
    print("rerun", len(selected), flush=True)
    games.write(a.output, a.workers, games.reference, selected)
