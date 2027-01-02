"""Exploratory restriction on earlier 191 games, separate from the held-out test."""

import argparse
from pathlib import Path

from scripts import audit206, duel207
from scripts.fresh198 import games


def old(root):
    for (series, n, f, s), b, t, h, y in audit206.archived(root):
        # All four perspectives of one physical board stay in one block.
        if (t ^ s) != f:
            raise ValueError("different original start")
        yield (series * 1000 + n, f, s), b, t, h, y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    data = list(old(a.root))
    if len(data) != 1152:
        raise ValueError("wrong development archive")
    games.write(a.out, a.workers, duel207.run, [(j, a.models, "gate") for j in data])
    duel207.report(data, a.out)
