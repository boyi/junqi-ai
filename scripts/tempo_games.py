"""Fresh paired controls for costly rescues, with both physical seats checked."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import margin_games as games
from scripts import margin_gamescore as score
from scripts.outlast_report import schedule
from scripts.rank_controls import control

TEST = ("160",)


def both(job):
    base = control(job)
    return base, score.run_game(base)


def run(folder, workers, replies=False, ledger=False):
    extra = (TEST, ("161",)) if replies else (TEST,)
    if ledger:
        extra = TEST, ("161",), ("162",)
    print("layouts", games.layouts(*extra), flush=True)
    jobs = schedule(extra[-1])
    folder.mkdir()
    with (
        (folder / "base").open("x") as a,
        (folder / "rescue").open("x") as b,
        ProcessPoolExecutor(workers, initializer=score.ev.web.setup) as pool,
    ):
        for n, (original, rescue) in enumerate(pool.map(both, jobs), 1):
            for x, f in ((original, a), (rescue, b)):
                print(json.dumps(x, separators=(",", ":")), file=f, flush=True)
            if not n % 4:
                print(n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=5)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ledger", action="store_true", help="use the new 162 split")
    mode.add_argument("--replies", action="store_true", help="use the new 161 split")
    run(**vars(p.parse_args()))
