"""Compare saved examples to an independently rotated replay of the entire split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.models import rival
from scripts.rival_fit import Table
from scripts.rival_rows import SPLITS, ev, records


def setup(folder, parts):
    global tables
    ev.web.setup()
    tables = {s: Table(folder, s) for s in parts}


def verify(job):
    part, n, start, r = job
    d = tables[part]
    if d.games[n] != (r["group"], r["game"]):
        raise ValueError("misordered controls")
    # The observer only sees its own pieces in the other seat. Track a
    # separate referee board for checking the label after feature extraction.
    b = r["board"].copy()
    m = Memory(private_setup(b, 0)[::-1], 1, 1 - r["first"])
    k = start
    for t, event in enumerate(r["events"]):
        if t and m.turn == 0:
            actions, x = rival.encode(
                ev.web.player.actor.search, m.board[::-1], m.history, m.quiet
            )
            i, j = event[1:3]
            a = int(d.offset[k])
            z = slice(a, a + len(actions))
            meta = [
                t,
                len(actions),
                actions.index((i, j)),
                -b[i] - 1,
                m.history[-1][3],
                event[3],
            ]
            if (
                meta != d.meta[k].tolist()
                or not torch.equal(torch.tensor(actions), d.actions[z])
                or not torch.equal(x, d.x[z])
            ):
                raise ValueError("changed inputs or labels")
            k += 1
        _, i, j, out, *_ = event
        if out != 2:
            b[j] = 0 if out == 3 else b[i]
        b[i] = 0
        m.push(reverse(event))
    if k - start != d.lengths[n]:
        raise ValueError("missing observations")
    return k - start


def jobs(source, folder, parts):
    data = {s: Table(folder, s) for s in parts}
    counts = dict.fromkeys(parts, 0)
    starts = counts.copy()
    for part, r in records(source, parts):
        n = counts[part]
        yield part, n, starts[part], r
        counts[part] += 1
        starts[part] += data[part].lengths[n]
    if any(len(data[s].games) != counts[s] for s in parts):
        raise ValueError("incomplete replay")


def run(source, folder, parts, workers):
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(folder, parts)
    ) as pool:
        print(
            "verified positions",
            sum(pool.map(verify, jobs(source, folder, parts), chunksize=4)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(SPLITS))
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
