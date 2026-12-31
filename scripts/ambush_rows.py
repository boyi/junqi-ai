"""Label offered targets and possible replies after freezing all attack features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from junqi._engine import moves

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models import ambush
from junqi.search.guard import after
from scripts import arsenal_games as agent
from scripts.after_rows import grouped


def label(board, m):
    # Hypothetical occupation even when the target would win. Only a weaker
    # target lets this attacker survive to face the backing piece.
    i, j = m
    b = after(board, i, j)
    return -board[j], max(
        (-b[x] for x, y in moves(b, 1) if y == j and -b[x] >= 2), default=0
    )


def samples(job):
    n, row = job
    out = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in range(2)]
        for t, e in enumerate(r["events"]):
            p, i, j, _k, *_ = e
            if t and not r["events"][t - 1][3]:
                v = mem[p].decision()
                rows = ambush.inputs(agent.actor, v)
                if rows:
                    other = mem[1 - p].board
                    b = [
                        x if x >= 0 else -other[59 - a if p else a]
                        for a, x in enumerate(v.board)
                    ]
                    for m, x in rows.items():
                        victim, back = label(b, m)
                        if x[victim - 1] <= 0 or x[10 + back] <= 0:
                            raise ValueError("missing referee label in support")
                        out.append(
                            [
                                n,
                                f,
                                p,
                                t,
                                *m,
                                b[m[0]],
                                m == rotate((i, j), p),
                                victim,
                                back,
                                *x,
                            ]
                        )
            for a in mem:
                a.push(e)
    return out


def run(base, sources, output, workers):
    if output.exists():
        raise FileExistsError(output)
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=agent.setup, initargs=(base,)
    ) as pool:
        for total, part in enumerate(
            pool.map(samples, grouped(sources), chunksize=4), 1
        ):
            rows.extend(part)
            if total % 128 == 0:
                print(total, len(rows), flush=True)
    x = np.asarray(rows, dtype=np.float32)
    if not rows or x.shape[1] != 10 + ambush.WIDTH:
        raise ValueError("invalid samples")
    with output.open("xb") as f:
        np.savez(f, rows=x, groups=total)
    print("layouts", total, "contacts", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
