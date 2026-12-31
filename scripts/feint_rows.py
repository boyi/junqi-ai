"""Build student inputs before pushing the move. Only targets see the reply."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models import feint
from junqi.models.survivor import evidence
from junqi.search.evidence import ORIGINS, Evidence
from scripts import arsenal_games as agent
from scripts.after_rows import grouped


def teacher(actor, u):
    """What the next player inferred, not the true identity of our advance."""
    e = Evidence(u.history, stable_sampling=True)
    cell = u.history[-1][2]
    if u.board[cell] != -13 or not u.history[-1][0]:
        raise ValueError("expected opponent's last move")
    p = evidence(actor, u, e)[ORIGINS.index(e.at[cell])].tolist()
    return p[9], sum(p[6:9])


def results(events, t):
    _, _, dst, k, *_ = events[t]
    if k:
        raise ValueError("expected a quiet move")
    _, _, j, r, *_ = events[t + 1]
    fight = j == dst
    taken = fight and r == 1
    back = (
        t + 2 < len(events) and events[t + 2][2] == dst and events[t + 2][3] in (1, 3)
    )
    return int(fight), int(taken and not back)


def samples(job):
    n, row = job
    out = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in range(2)]
        events = r["events"]
        for t, e in enumerate(events[:-1]):
            p, i, j, k, *_ = e
            x = None
            if not k:
                v = mem[p].decision()
                m = rotate((i, j), p)
                if feint.eligible(v, m):
                    x = feint.encode(agent.actor.search, v, m)
            for a in mem:
                a.push(e)
            if x is not None:
                y = teacher(agent.actor, mem[1 - p].decision())
                out.append([n, f, p, t, *m, v.board[m[0]], *y, *results(events, t), *x])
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
    if not rows or x.shape[1] != 11 + feint.WIDTH:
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
