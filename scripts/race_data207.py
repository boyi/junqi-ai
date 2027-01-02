"""Learn from quiet moves in old full games. Keep each entire game in one split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from junqi._engine import Game

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.race207 import HORIZON, Position
from scripts import field207, samples203
from scripts.fresh198 import fresh192


def targets(score, kind, remaining):
    """Rows use [loss, draw, win] and [flag loss, blocked loss, ongoing/draw, blocked win, flag win]."""
    if score not in (0, 0.5, 1) or remaining < 0:
        raise ValueError("invalid score or horizon")
    if score == 0.5:
        if kind in ("flag", "blocked"):
            raise ValueError("inconsistent ending")
        return 1, 2
    if kind not in ("flag", "blocked"):
        raise ValueError("unexpected decisive result")
    soon = (
        2
        if remaining > HORIZON
        else 2 + int(2 * score - 1) * (2 if kind == "flag" else 1)
    )
    return int(2 * score), soon


def rows(job):
    gid, b, f, h = job
    g = Game(b, f)
    private = [Memory(private_setup(b, s), s, f) for s in (0, 1)]
    items = []
    for k, e in enumerate(h):
        s = e[0]
        mem = private[s]
        if k >= 30 and not e[3] and mem.quiet < 60:
            v = mem.decision()
            m = rotate(e[1:3], s)
            x = Position(v).row(m)
            items.append((s, k, x))
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("different combat")
        for t in private:
            t.push(e)
    if not g.is_terminal():
        raise ValueError("unfinished record")
    y = g.get_rewards()
    reason = g.result()[1]
    return [
        (gid, k, *targets((1 + y[s]) / 2, reason, len(h) - 1 - k), *x)
        for s, k, x in items
    ]


def archive(root, dev):
    seen = set()
    for i, (_, b, f, h) in enumerate(samples203.references(root)):
        seen.update(fresh192.check.layout(b))
        if not dev:
            yield i, b, f, h
    if dev:
        for n, (_, b, f, h, _) in enumerate(field207.development(root)):
            if seen & fresh192.check.layout(b):
                raise ValueError("old training formation in development")
            if n % 2 == 0:
                yield n // 2, b, f, h


def save(jobs, path, workers):
    data = []
    with ProcessPoolExecutor(workers) as pool:
        for n, batch in enumerate(pool.map(rows, jobs, chunksize=8), 1):
            data.extend(batch)
            if n % 256 == 0:
                print(n, len(data), flush=True)
    arr = np.asarray(data, dtype=np.float32)
    print(n, arr.shape, np.bincount(arr[:, 3].astype(int)), flush=True)
    with path.open("xb") as out:
        np.save(out, arr, allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("archive", "dev", "test"))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    if a.kind == "test":
        items = (
            (n // 2, b, f, h)
            for n, (_, b, f, h, _) in enumerate(field207.read(a.source))
            if n % 2 == 0
        )
    else:
        items = archive(a.source, a.kind == "dev")
    save(items, a.out, a.workers)
