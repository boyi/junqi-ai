"""Generate pre-combat views before consulting referee labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.commander import INDEX, encode
from junqi.search.bomb_choice import offer
from junqi.search.evidence import ORIGINS, combat
from scripts import siege_trial as agent
from scripts.after_rows import grouped
from scripts.bomb_pairs import candidates


def examples(row, n, offers):
    if offers:
        # The same one-offer-per-layout protocol as 099. Do not skip on
        # to a different decision if the first target cannot be commander.
        options = list(candidates(row))
        Random(990001 + n).shuffle(options)
        for key, v, old, *_ in options:
            pair = offer(agent.actor, v, old)
            if pair:
                yield key, v, pair.bomb, None
                return
        return
    for f, record in enumerate(row["pair"]):
        mem = [Memory(private_setup(record["initial"], p), p, f) for p in (0, 1)]
        for t, event in enumerate(record["events"]):
            side, i, j, result, *_ = event
            u = mem[side]
            if u.board[j] == -13 and u.moved[j] and -12 not in u.board:
                yield (f, side, t), u.decision(), rotate((i, j), side), result
            for u in mem:
                u.push(event)


def rows(item, *, offers=False):
    n, row = item
    out = []
    for (f, p, t), v, m, result in examples(row, n, offers):
        if m not in v.actions:
            raise ValueError("illegal contact")
        i, j = m
        encoded = encode(agent.actor, v, j)
        if encoded is None:
            continue
        x, k, base = encoded
        # The full layout never enters encode. Lookup by origin, not by the
        # target's current location, and keep all labels out of the features.
        b = row["pair"][f]["initial"]
        army = [-r for r in b[::-1]] if p else b
        y = INDEX[army.index(-9)]
        rank = -army[ORIGINS[k]]
        if not x[y, 0] or (rank == 9) != (y == k):
            raise ValueError("commander not supported")
        if result is not None and combat(v.board[i], rank) != result:
            raise ValueError("wrong label")
        key = [n, f, p, t, i, j, v.board[i], k, rank, y]
        out.append((key, base, x.numpy()))
    return out


def contacts(item):
    return rows(item)


def shots(item):
    return rows(item, offers=True)


def build(base, sources, output, workers, offers):
    if output.exists():
        raise FileExistsError(output)
    batch = []
    with ProcessPoolExecutor(
        workers, initializer=agent.setup, initargs=(base,)
    ) as pool:
        jobs = pool.map(shots if offers else contacts, grouped(sources), chunksize=8)
        for n, items in enumerate(jobs, 1):
            batch.extend(items)
            if n % 256 == 0:
                print(n, len(batch), flush=True)
    if not batch:
        raise ValueError("no observations")
    key, prob, x = zip(*batch, strict=True)
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            key=np.asarray(key, np.int32),
            base=np.asarray(prob),
            x=np.stack(x),
            groups=n,
            offers=offers,
        )
    print("layouts", n, "positions", len(batch))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--offers", action="store_true")
    build(**vars(parser.parse_args()))
