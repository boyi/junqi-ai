"""After-the-fact diagnosis of two short losses. Never select a live move by its result."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search.advance140 import State
from scripts import arbiter_cases as cases
from scripts import arbiter_screen as scan

ev = cases.ev
LOSSES = {54: 39, 113: 46}


@torch.no_grad()
def targets(path, earlier):
    offset = 6 if earlier else 0
    found = set()
    base = ev.web.player
    for g in scan.source([path], True):
        n = g["game"]
        if n not in LOSSES:
            continue
        h, b, f = g["events"], g["board"], g["first"]
        if g["score"] or h[-1][3] != 4:
            raise ValueError("expected flag loss")
        own = private_setup(b, 0)
        state = None
        for t, e in enumerate(h):
            if t > LOSSES[n] - offset:
                break
            if e[0]:
                continue
            old, next_state = base.step(own, 0, f, h[:t], state)
            if old != tuple(e[1:3]):
                raise ValueError("control did not reproduce")
            if t >= LOSSES[n] - offset - 4:
                if state not in (None, State()) or next_state != State():
                    raise ValueError("pending plan")
                v = reconstruct(own, 0, f, h[:t])
                found.add((n, t))
                print("turn", n, t + 1, len(v.actions), old, flush=True)
                for m in v.actions:
                    yield n, b, f, h, t, m
            state = next_state
    if found != {(n, t - offset - d) for n, t in LOSSES.items() for d in (0, 2, 4)}:
        raise ValueError("missing turn")


@torch.no_grad()
def evaluate(item):
    n, b, f, h, t, m = item
    player = cases.Forced(t, m)
    line, y = ev.arena.play(player, b, f, 0, prefix=h[:t])
    if (
        ev.arena.play(player, b, f, 1, prefix=h[:t]) != (line, y)
        or ev.arena.result(b, f, line) != y
        or tuple(line[t][1:3]) != m
        or (m == tuple(h[t][1:3]) and line != h)
    ):
        raise ValueError("mismatched continuation")
    return [n, t + 1, *m, len(line) - t, y]


def run(path, workers, earlier):
    ev.web.setup()
    items = list(targets(path, earlier))
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for result in pool.map(evaluate, items):
            print(json.dumps(result), flush=True)
    print("done", len(items))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--earlier", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
