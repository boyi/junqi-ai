"""Build private-view continuations for the original and the first alternative army."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from scripts import arbiter_cases as cases
from scripts import outlast_study as page

ev = cases.ev


@torch.no_grad()
def line(item):
    key, arm, b, f, h = item
    t, hit, wait = cases.CASES[key]
    player = cases.Forced(t, wait if arm == 1 else hit)
    result = ev.arena.play(player, b, f, 0, prefix=h)
    events, y = ev.arena.play(player, b, f, 1, prefix=h)
    if result != (events, y) or events[:t] != h:
        raise ValueError("different continuation")
    return key, arm, page.arm(b, f, events, y)


def run(paths, output, workers):
    ev.web.setup()
    tasks = []
    packs = {}
    for g in cases.rank_mine.source(paths, "past"):
        key = g["group"], g["game"]
        if key in cases.CASES:
            b, f, h = g["board"], g["first"], g["events"]
            t = cases.CASES[key][0]
            packs[key] = {
                "at": t,
                "own": private_setup(b, 0)[30:],
                "games": [page.arm(b, f, h, g["score"])],
            }
            tasks.append((key, 1, b, f, h[:t]))
    for key, i, b, f, h in cases.positions(paths, 12):
        if i == 0:
            if private_setup(b, 0)[30:] != packs[key]["own"]:
                raise ValueError("different player")
            tasks.append((key, 2, b, f, h))
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for k, i, r in pool.map(line, tasks):
            if len(packs[k]["games"]) != i:
                raise ValueError("out of order")
            packs[k]["games"].append(r)
            print(k, i, r["score"], flush=True)
    with output.open("x") as dst:
        json.dump([packs[k] for k in cases.CASES], dst, separators=(",", ":"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
