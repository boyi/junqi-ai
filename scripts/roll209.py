"""Paired terminal supervision from counterfactual play on synthetic armies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from zlib import crc32

import torch

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search.pair209 import Pair, canonical
from junqi.search.sampling import opening
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts.fresh198 import games, player
from scripts.samples203 import references


def proposals(actor, b, f, h):
    """Only use the recorded action to select its pair, never as a label."""
    own = [Memory(private_setup(b, s), s, f) for s in (0, 1)]
    used = set()
    for event in h:
        seat = event[0]
        if seat not in used:
            v = own[seat].decision()
            picked = canonical(actor, v, rotate(event[1:3], seat))
            if picked:
                used.add(seat)
                yield seat, picked[0]
                if len(used) == 2:
                    break
        for mem in own:
            mem.push(event)


def unpack(row):
    h = row["events"]
    v = reconstruct([0] * 30 + row["own"], 0, h[0][0], h)
    hit, quiet = tuple(row["hit"]), tuple(row["quiet"])
    if (
        hit not in v.actions
        or quiet not in v.actions
        or hit[1] != h[-1][2]
        or v.board[hit[1]] != -13
        or v.board[quiet[1]]
    ):
        raise ValueError("unpaired actions")
    return Pair(v, hit, quiet)


def metadata(pair):
    v = pair.view
    return {
        "own": opening(v)[30:],
        "events": [[*e[:4], *e[5:]] for e in v.history],
        "hit": pair.hit,
        "quiet": pair.quiet,
    }


def worlds(pair, count):
    v = pair.view
    tag = crc32(str((v.board, v.history)).encode(), 209)
    for board in draws(v, count, tag):
        for move in (pair.hit, pair.quiet):
            sim = Simulation(board, v.history)
            if sim.decision() != v:
                raise ValueError("hidden assignment changed prefix")
            sim.move(move)
            yield sim


def result(sim):
    if not sim.game.is_terminal():
        raise ValueError("incomplete continuation")
    h = sim.prefix
    _, _, j, z, *_ = h[0]
    reply = len(h) > 1 and h[1][2] == j and h[1][3] in (1, 3)
    return [
        (1 + sim.game.get_rewards()[0]) / 2,
        z,
        int(reply),
        len(h),
        sim.game.result()[1],
    ]


@torch.no_grad()
def batch(job):
    items, count = job
    actor = player().actor
    pairs = [
        (group, n, seat, pair)
        for n, (group, b, f, h) in items
        for seat, pair in proposals(actor, b, f, h)
    ]
    sims = [sim for *_, pair in pairs for sim in worlds(pair, count)]
    finish(actor, sims)
    rows = []
    for index, (group, n, seat, pair) in enumerate(pairs):
        row = metadata(pair)
        if unpack(row) != pair:
            raise ValueError("cannot reproduce masked input")
        paths = [result(s) for s in sims[2 * index * count : 2 * (index + 1) * count]]
        rows.append({"group": group, "game": n, "seat": seat, **row, "paths": paths})
    return rows


def jobs(root, count):
    stream = enumerate(references(root))
    while chunk := list(islice(stream, 8)):
        yield chunk, count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--count", type=int, default=4)
    args = p.parse_args()
    if args.count < 1:
        p.error("positive count required")
    total = 0
    with (
        args.out.open("x") as stream,
        ProcessPoolExecutor(args.workers, initializer=games.ev.web.setup) as pool,
    ):
        for n, rows in enumerate(pool.map(batch, jobs(args.archive, args.count)), 1):
            total += len(rows)
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=stream)
            if n % 8 == 0:
                stream.flush()
                print(n * 8, total, flush=True)
    print(n, total, flush=True)
