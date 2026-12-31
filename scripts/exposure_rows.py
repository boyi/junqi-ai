"""Supervise masked quiet moves with subsequent public fights and referee scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.exposure import eligible, encode
from scripts import siege_trial as agent
from scripts.after_rows import grouped


def labels(board, events, winner, cost, horizon=8):
    """From just before the proposed quiet move, using referee identities only here."""
    side, _, dst, kind, *_ = events[0]
    if kind:
        raise ValueError("expected a quiet first move")
    taken = len(events) > 1 and events[1][2] == dst and events[1][3] == 1
    back = len(events) > 2 and events[2][2] == dst and events[2][3] in (1, 3)
    net = 0.0
    b = list(board)
    for p, i, j, k, *_ in events[: horizon + 1]:
        sign = 1 if p == side else -1
        if k in (1, 3):
            net += sign * cost[abs(b[j])]
        if k in (2, 3):
            net -= sign * cost[abs(b[i])]
        if k == 3:
            b[j] = 0
        elif k in (0, 1, 4):
            b[j] = b[i]
        b[i] = 0
    if len(events) <= horizon + 1 and winner != 2:
        net += 1.5 if side == winner else -1.5
    return int(taken and not back), net


def rows(item):
    n, row = item
    out = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        board = r["initial"].copy()
        for t, event in enumerate(r["events"]):
            side, i, j, k, *_ = event
            if eligible(mem[side].board, (i, j)):
                v = mem[side].decision()
                m = rotate((i, j), side)
                x = encode(agent.actor, v, m)
                if x is not None:
                    y = labels(
                        board,
                        r["events"][t:],
                        r["result"][0],
                        agent.actor.search.material,
                    )
                    out.append((n, f, side, t, *m, v.board[m[0]], *y, *x))
            for u in mem:
                u.push(event)
            if k == 3:
                board[j] = 0
            elif k in (0, 1, 4):
                board[j] = board[i]
            board[i] = 0
    return out


def build(base, sources, output, workers):
    if output.exists():
        raise FileExistsError(output)
    batch = []
    with ProcessPoolExecutor(
        workers, initializer=agent.setup, initargs=(base,)
    ) as pool:
        for n, results in enumerate(pool.map(rows, grouped(sources), chunksize=16), 1):
            batch.extend(results)
            if n % 256 == 0:
                print(n, len(batch), flush=True)
    if not batch:
        raise ValueError("no observations")
    with output.open("xb") as f:
        np.savez_compressed(f, rows=np.array(batch, np.float32), groups=n)
    print("layouts", n, "observations", len(batch))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    build(**vars(p.parse_args()))
