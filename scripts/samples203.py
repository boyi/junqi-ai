"""Replay complete records. The referee labels only after forming private features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from junqi._engine import Game

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.retaliation203 import describe, eligible
from scripts import reexposure_games as games
from scripts.labels202 import label


def actual(h, k):
    """0 for no removal, 1 for an outright capture and 2 for a trade."""
    if h[k][3] != 1 or k + 1 == len(h):
        return 0
    reply = h[k + 1]
    if reply[2] != h[k][2]:
        return 0
    return {1: 1, 2: 0, 3: 2}[reply[3]]


@torch.no_grad()
def extract(b, f, h, search, *, only=None):
    g = Game(b, f)
    own = [Memory(private_setup(b, s), s, f) for s in (0, 1)]
    for k, e in enumerate(h):
        s = e[0]
        if k >= 30 and (only is None or s == only):
            v = own[s].decision()
            m = rotate(e[1:3], s)
            if eligible(v, m):
                x = describe(search, v, m)
                # No board, later events or opponent memory is available to describe().
                board, seat, _ = g.get_global_state()
                if seat != s:
                    raise ValueError("incorrect physical seat")
                y = label(games.flip(board) if s else board, m)
                z = actual(h, k)
                if (z and y != 1) or (y == 1 and (x[0] <= 0 or k + 1 == len(h))):
                    raise ValueError("impossible reply label")
                yield k, m, x, y, z
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("bad event")
        for mem in own:
            mem.push(e)
    if not g.is_terminal():
        raise ValueError("incomplete game")


def references(root):
    from scripts.fresh192 import check
    from scripts.fresh203 import openings
    from scripts.labels202 import references as archived

    excluded = {key for _, b, _ in openings() for key in check.layout(b)}
    for job in archived(root):
        if excluded & check.layout(job[1]):
            raise ValueError("reused test layout")
        yield job


def run(job):
    from scripts.fresh198 import player

    idx, b, f, h = job
    rows = extract(b, f, h, player().actor.search)
    return [(idx, y, z, *x) for _, _, x, y, z in rows]


def save(root, out, workers):
    rows = []
    with ProcessPoolExecutor(workers, initializer=games.ev.web.setup) as pool:
        for i, batch in enumerate(pool.map(run, references(root), chunksize=8), 1):
            rows.extend(batch)
            if i % 256 == 0:
                print(i, len(rows), flush=True)
    with out.open("xb") as stream:
        np.save(stream, np.asarray(rows, dtype=np.float64), allow_pickle=False)
    print(i, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    save(a.root, a.output, a.workers)
