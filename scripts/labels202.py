"""Authoritative labels. Only the referee sees the true board after feature extraction."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from junqi._engine import Game, moves

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.battle202 import WIDTH, contacts
from junqi.search.evidence import combat
from scripts import reexposure_games as games


def label(b, action):
    i, j = action
    rank = b[i]
    if not 1 <= rank <= 10 or not -12 <= b[j] < 0:
        raise ValueError("referee needs two ranks")
    result = combat(rank, -b[j])
    if result != 1:
        return {2: 3, 3: 2, 4: 0}[result]
    after = list(b)
    after[i], after[j] = 0, rank
    return int(
        any(y == j and combat(-after[x], rank) in (1, 3) for x, y in moves(after, 1))
    )


def references(root):
    from scripts import fit200, fresh202

    excluded = {
        k for _, b, _ in fresh202.openings() for k in fit200.archive.check.layout(b)
    }
    checked = fit200.history(root, excluded)
    count = 0
    for idx, name in enumerate(fit200.FILES):
        with (root / name).open() as stream:
            for record in map(json.loads, stream):
                b, f, h = record["board"], record["first"], record["events"]
                if next(checked) != (b[30:], games.flip(b)[30:], f, record["score"]):
                    raise ValueError("wrong archived board")
                count += 1
                yield idx, b, f, h
    if next(checked, None) is not None or count != 4544:
        raise ValueError("missing training rows")


@torch.no_grad()
def extract(b, f, h, search):
    g = Game(b, f)
    own = [Memory(private_setup(b, s), s, f) for s in (0, 1)]
    for k, e in enumerate(h):
        seat = e[0]
        if k >= 30:
            v = own[seat].decision()
            rows = contacts(search, v)
            if rows:
                board, turn, _ = g.get_global_state()
                if turn != seat:
                    raise ValueError("wrong seat")
                if seat:
                    board = games.flip(board)
                played = rotate(e[1:3], seat)
                for m, x in rows.items():
                    target = label(board, m)
                    if x[target] <= 0:
                        raise ValueError("possible outcome ruled out")
                    if m == played and e[3] not in ((1, 4), (1,), (3,), (2,))[target]:
                        raise ValueError("combat label mismatch")
                    yield k, m, x, target, m == played
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("bad historical event")
        for mem in own:
            mem.push(e)
    if not g.is_terminal():
        raise ValueError("incomplete historical game")


def run(job):
    from scripts.fresh198 import player

    idx, b, f, h = job
    rows = [
        [y, float(played), *x]
        for _, _, x, y, played in extract(b, f, h, player().actor.search)
    ]
    return idx, np.array(rows, dtype=np.float32).reshape(-1, WIDTH + 2)


def save(root, out, workers):
    out.mkdir()
    current = 0
    batch = []
    with ProcessPoolExecutor(workers, initializer=games.ev.web.setup) as pool:
        for n, (idx, rows) in enumerate(
            pool.map(run, references(root), chunksize=4), 1
        ):
            if idx != current:
                np.save(
                    out / f"{current}.npy", np.concatenate(batch), allow_pickle=False
                )
                current, batch = idx, []
            batch.append(rows)
            if n % 64 == 0:
                print(n, idx, flush=True)
    np.save(out / f"{current}.npy", np.concatenate(batch), allow_pickle=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    save(a.root, a.out, a.workers)
