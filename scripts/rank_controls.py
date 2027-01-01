"""Regenerate 140 controls for both seats without touching the comparator."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import bucket
from scripts import active_eval as ev
from scripts import horizon_games as archive

FRESH = ("154",)
PREVIOUS = archive.HISTORY + archive.FRESH + ("153", "153b")


def layouts():
    parts = []
    for groups in (archive.games.GROUPS["train"], PREVIOUS, FRESH):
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


def play(player, b, f):
    h, y = ev.arena.play(player, b, f, 0)
    if ev.arena.play(player, b, f, 1) != (h, y) or ev.arena.result(b, f, h) != y:
        raise ValueError("seat or terminal mismatch")
    return h, y


@torch.no_grad()
def control(job):
    key, n, b, f = job
    if bucket(b[30:]) != 9 or bucket([-x for x in b[:30][::-1]]) != 9:
        raise ValueError("not a held layout")
    h, y = play(ev.web.player, b, f)
    return {"group": key, "game": n, "board": b, "first": f, "events": h, "score": y}


def run(output, workers):
    print("layouts", layouts(), flush=True)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for g in pool.map(control, archive.prev.schedule(FRESH)):
            print(json.dumps(g, separators=(",", ":")), file=out, flush=True)
            if not g["game"] % 8:
                print(g["game"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
