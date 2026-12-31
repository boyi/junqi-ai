"""Generate counterfactual labels with the replying player's own observation."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.models.priority import infer, load
from junqi.models.response import features, geometry
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from scripts import arsenal_games as agent
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.fit_priority import data


def select(source, weights, count):
    a, b, n = data(source)
    if not 0 < count <= n:
        raise ValueError("expected a positive training split")
    take = a[:, 0] < count
    a, b = a[take], b[take]
    p, _ = infer(load(weights), a[:, 10:], b[:, 10:])
    # Include near misses to learn the boundary. Deduplicate shared attackers.
    keep = p[:, 2] >= 0.25
    jobs = defaultdict(dict)
    for row in torch.cat((a[keep], b[keep])):
        k, f, side, t, i, j = map(int, row[:6])
        jobs[k][f, side, t, i, j] = row[10:].tolist()
    return jobs


def label(actor, b, v, m, geom):
    """Only the referee sees b. A terminal contact cannot have a reply."""
    s = Simulation(b, v.history)
    if s.decision() != v:
        raise ValueError("inconsistent pre-move view")
    j = m[1]
    r = -s.game.get_global_state()[0][j]
    if not 1 <= r <= 10:
        raise ValueError("wrong rank")
    s.move(m)
    if s.prefix[0][3] != 2 or s.game.is_terminal():
        return r, 0
    u = s.decision()
    # Check the public geometric test against the referee without revealing the reply.
    can = any(
        i == 59 - j and 0 < v.board[59 - d] < r and 59 - d != m[0] for i, d in u.actions
    )
    if can != bool(geom[r - 1][0]):
        raise ValueError("incorrect reply geometry")
    if not can:
        return r, 0
    s.move(choose(actor, u))
    _, i, _, result, *_ = s.prefix[1]
    return r, int(i == j and result == 1)


def collect(job):
    n, row, actions = job
    out = []
    for (f, p, t, i, j), x in actions.items():
        r = row["pair"][f]
        if r["first"] != f or r["events"][t][0] != p:
            raise ValueError("seat mismatch")
        v = decision(r, t)
        m = (i, j)
        if (
            not v.history
            or v.history[-1][2:4] != (j, 0)
            or round(x[41] * 10) != v.board[i]
        ):
            raise ValueError("stale features")
        geom = geometry(v, m)
        z = features(x, geom)
        b = r["initial"] if not p else [-a for a in r["initial"][::-1]]
        rank, hit = label(agent.actor, b, v, m, geom)
        if x[rank - 1] <= 0:
            raise ValueError("unsupported label")
        out.append([n, f, p, t, i, j, rank, hit, *z])
    return out


def run(base, weights, source, sources, output, count, workers):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    jobs = select(source, weights, count)
    games = [(i, row, jobs.get(i, {})) for i, row in grouped(sources)]
    if len(games) != count:
        raise ValueError("wrong training layouts")
    print("layouts", count, "actions", sum(len(j) for j in jobs.values()), flush=True)
    table = []
    with ProcessPoolExecutor(
        workers, initializer=agent.setup, initargs=(base,)
    ) as pool:
        for k, part in enumerate(pool.map(collect, games, chunksize=5), 1):
            table.extend(part)
            if k % 256 == 0:
                print(k, len(table), flush=True)
    if not table:
        raise ValueError("empty training data")
    rows = np.asarray(table, dtype=np.float32)
    with output.open("xb") as f:
        np.savez(f, rows=rows, groups=count)
    print("shape", rows.shape, "doubles", int(rows[:, 7].sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "weights", "source", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
