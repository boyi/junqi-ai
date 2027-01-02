"""Use original machine armies only to score masked counterfactual decisions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.search.guard import entrances
from junqi.search.reflection import flip, reflected
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import roll209, table209
from scripts.fresh198 import games, player
from scripts.samples203 import references


def cases(root, rows):
    # Rebuild every decision from the observer to catch reordered records,
    # incorrect alternatives and missing examples, including skipped seats.
    stream = iter(table209.read(rows))
    for n, (group, b, f, h) in enumerate(references(root)):
        for seat, pair in roll209.proposals(player().actor, b, f, h):
            row = next(stream, None)
            meta = roll209.metadata(pair)
            if (
                row is None
                or (group, n, seat) != (row["group"], row["game"], row["seat"])
                or roll209.unpack(row) != pair
            ):
                raise ValueError("missing or mismatched observer")
            a, t, line = games.orient(b, f, h, seat)
            if a.index(12) % 5 < 2:
                a, line = flip(a), reflected(line)
            k = len(meta["events"])
            old = tuple(line[k][1:3])
            if (
                list(a[30:]) != meta["own"]
                or line[:k] != meta["events"]
                or t != line[0][0]
                or old not in (pair.hit, pair.quiet)
            ):
                raise ValueError("bad alignment")
            yield n, seat, int(old == pair.hit), meta, a
    if next(stream, None) is not None:
        raise ValueError("trailing examples")


def race(army, line):
    """Discount the first successful arrival at each actual flag, for labels only."""
    gates = [entrances(army.index(rank)) for rank in (-12, 12)]
    speed = [0.0, 0.0]
    for k, (p, _, j, z, *_) in enumerate(line[:12]):
        if not speed[p] and (z == 4 or (j in gates[p] and z in (0, 1))):
            speed[p] = 1 - k / 12
    return speed[0] - speed[1]


@torch.no_grad()
def evaluate(rows):
    sims = []
    for _, _, _, meta, army in rows:
        pair = roll209.unpack(meta)
        for move in (pair.hit, pair.quiet):
            sim = Simulation(army, pair.view.history)
            if sim.decision() != pair.view:
                raise ValueError("different private state")
            sim.move(move)
            sims.append(sim)
    finish(player().actor, sims)
    output = []
    for i, (n, seat, played, _, army) in enumerate(rows):
        a, b = sims[2 * i : 2 * i + 2]
        output.append(
            {
                "game": n,
                "seat": seat,
                "hit": played,
                "paths": [roll209.result(a), roll209.result(b)],
                "speed": [race(army, a.prefix), race(army, b.prefix)],
            }
        )
    return output


def batches(root, rows):
    from itertools import islice

    stream = cases(root, rows)
    while chunk := list(islice(stream, 32)):
        yield chunk


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("rows", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(1)
    total = 0
    with (
        args.out.open("x") as target,
        ProcessPoolExecutor(args.workers, initializer=games.ev.web.setup) as pool,
    ):
        for batch in pool.map(evaluate, batches(args.root, args.rows)):
            for row in batch:
                print(json.dumps(row, separators=(",", ":")), file=target)
            total += len(batch)
            if total % 512 == 0:
                target.flush()
                print(total, flush=True)
    print(total, flush=True)
