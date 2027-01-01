"""New controls with both initiatives and reflected-seat verification."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import rank_controls as controls

ev = controls.ev
archive = controls.archive
NEW = ("155",)
EXTRA = ("155b",)
HISTORY = controls.PREVIOUS + controls.FRESH


def layouts():
    parts = []
    for groups in (archive.games.GROUPS["train"], HISTORY, NEW, EXTRA):
        halves = {
            x
            for _, _, b, _ in archive.prev.schedule(groups)
            for x in archive.prev.check.layout(b)
        }
        if len(halves) != 3 * sum(archive.prev.SCHEDULE[g][1] for g in groups):
            raise ValueError("duplicate layout")
        parts.append(halves)
    archive.prev.check.separate(*parts)
    return list(map(len, parts))


def run(output, workers, extra):
    print("layouts", layouts(), flush=True)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for g in pool.map(
            controls.control, archive.prev.schedule(EXTRA if extra else NEW)
        ):
            print(json.dumps(g, separators=(",", ":")), file=out, flush=True)
            if not g["game"] % 8:
                print(g["game"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--extra", action="store_true")
    run(**vars(p.parse_args()))
