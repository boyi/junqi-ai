"""Separate control schedules for early defence, with seat and referee checks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import bucket
from scripts import arbiter_games as old
from scripts import arbiter_screen as screen

archive = old.archive
ev = old.ev
FRESH = ("156",)


def layouts(fresh=FRESH):
    parts = []
    for groups in (
        archive.games.GROUPS["train"],
        old.HISTORY + old.NEW + old.EXTRA,
        *((FRESH,) if fresh != FRESH else ()),
        fresh,
    ):
        halves = {
            x
            for _, _, b, _ in archive.prev.schedule(groups)
            for x in archive.prev.check.layout(b)
        }
        if len(halves) != 3 * sum(archive.prev.SCHEDULE[g][1] for g in groups):
            raise ValueError("repeated opening")
        parts.append(halves)
    archive.prev.check.separate(*parts)
    return list(map(len, parts))


def source(paths, fresh, groups=FRESH):
    if not fresh:
        if len(paths) != 7:
            raise ValueError("expected seven control files")
        yield from screen.source(paths[:5], False)
        yield from screen.source(paths[5:6], True)
        yield from screen.source(paths[6:], "extra")
        return
    if len(paths) != 1:
        raise ValueError("expected new controls")
    with paths[0].open() as src:
        for job, g in zip(
            archive.prev.schedule(groups), map(json.loads, src), strict=True
        ):
            b, f = g["board"], g["first"]
            if (
                job != (g["group"], g["game"], b, f)
                or bucket(b[30:]) != 9
                or bucket([-r for r in b[:30][::-1]]) != 9
                or ev.arena.result(b, f, g["events"]) != g["score"]
            ):
                raise ValueError("wrong control game")
            yield g


def run(output, workers, groups=FRESH):
    print("layouts", layouts(groups), flush=True)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for g in pool.map(old.controls.control, archive.prev.schedule(groups)):
            print(json.dumps(g, separators=(",", ":")), file=out, flush=True)
            if not g["game"] % 8:
                print(g["game"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument(
        "--price", dest="groups", action="store_const", const=("158",), default=FRESH
    )
    run(**vars(p.parse_args()))
