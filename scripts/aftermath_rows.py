"""Train only on earlier search games. Never feed future events to the encoder."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import aftermath as policy
from scripts import column_games, margin_games, price_rows
from scripts import margin_follow as follow
from scripts import margin_gamescore as score

ev = score.ev


def pressure(h, seat):
    """A surviving arrival on one of the last two rows in four more turns."""
    for i in range(1 if seat else 2, min(9, len(h)), 2):
        p, _, j, o, *_ = h[i]
        if p != seat:
            raise ValueError("not alternating")
        if o not in (0, 1, 4) or not (j >= 50 if seat else j < 10):
            continue
        if i + 1 >= len(h) or h[i + 1][2] != j or h[i + 1][3] not in (1, 3):
            return True
    return False


def labels(v, s, h, y):
    return (
        y,
        score.lost(v, h) or follow.two_turns(s, h),
        pressure(h, 1),
        pressure(h, 0),
    )


def row(args):
    own, f, h, y = args
    a = Memory(own, 0, f)
    b = Memory(own[::-1], 1, 1 - f)
    samples = []
    for t, e in enumerate(h):
        if (
            t >= 8
            and not e[0]
            and a.quiet < 60
            and not a.board[e[2]]
            and t + 1 < len(h)
        ):
            v = a.decision()
            if b.decision() != v:
                raise ValueError("different seats")
            m = tuple(e[1:3])
            x = policy.encode(ev.web.player.actor, v, m)
            # Only here look at what happened after the move.
            reply = x.actions.index(tuple(h[t + 1][1:3]))
            target = labels(
                v, {"own": own, "first": f, "prefix": h[:t]}, h[t : t + 10], y
            )
            samples.append((x.state, x.rows.numpy(), [len(x.actions), reply], target))
        a.push(e)
        b.push(reverse(e))
    if not samples:
        return
    state, rows, index, target = zip(*samples, strict=True)
    return (
        np.array(state, np.float32),
        np.concatenate(rows),
        np.array(index, np.int64),
        np.array(target, np.float32),
    )


def source(paths):
    if len(paths) != 8:
        raise ValueError("expected eight archives")
    yield from column_games.source(paths[:7], False)
    yield from column_games.source(paths[7:], True)


def masked(g):
    return private_setup(g["board"], 0), g["first"], g["events"], g["score"]


def run(paths, folder, workers):
    print("layouts", margin_games.layouts(("160",), ("161",)), flush=True)
    folder.mkdir()
    games = iter(source(paths))
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for name, groups in (("fit", price_rows.FIT), ("valid", price_rows.VALID)):
            jobs = []
            keys = []
            for tag, n, b, f in column_games.archive.prev.schedule(groups):
                g = next(games)
                if (tag, n, b, f) != (g["group"], g["game"], g["board"], g["first"]):
                    raise ValueError("wrong training split")
                keys.append((tag, n))
                jobs.append(masked(g))
            output = []
            for i, r in enumerate(pool.map(row, jobs, chunksize=2), 1):
                output.append(r)
                if i % 128 == 0:
                    print(name, i, flush=True)
            packed = [x for x in output if x is not None]
            arrays = [
                torch.from_numpy(np.concatenate(xs)) for xs in zip(*packed, strict=True)
            ]
            lengths = [len(x[0]) if x else 0 for x in output]
            with (folder / f"{name}.pt").open("xb") as out:
                torch.save({"keys": keys, "lengths": lengths, "data": arrays}, out)
            print(name, len(output), [tuple(x.shape) for x in arrays], flush=True)
            del arrays, packed, output
        if next(games, None) is not None:
            raise ValueError("surplus games")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("paths", nargs=8, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
