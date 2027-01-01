"""Independent challenge games, disjoint even under reflection."""

import argparse
from pathlib import Path

from scripts import column_games as games
from scripts import price_rows as data

TEST = ("159",)


def layouts(*extra):
    archive = games.archive
    splits = []
    for groups in (
        archive.games.GROUPS["train"],
        data.FIT,
        data.VALID,
        data.TEST,
        TEST,
        *extra,
    ):
        armies = {
            k
            for _, _, b, _ in archive.prev.schedule(groups)
            for k in archive.prev.check.layout(b)
        }
        if len(armies) != 3 * sum(archive.prev.SCHEDULE[g][1] for g in groups):
            raise ValueError("duplicate layouts")
        splits.append(armies)
    archive.prev.check.separate(*splits)
    return list(map(len, splits))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    print("all splits", layouts(), flush=True)
    games.run(args.output, args.workers, TEST)
