"""Find pressure positions using public histories, never a recorded next move."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, islice
from pathlib import Path

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, replay
from junqi.search import route_attack as route
from scripts import gate_positions, route_check


def pick(v):
    if (-12 not in v.board and v.board[1] < 0 and v.board[3] < 0) or sum(
        x < 0 for x in v.board
    ) > 14:
        return None
    if not any(j < 10 for _, j in v.actions):
        return None
    flags = [i for i in (1, 3) if v.board[i] < 0]
    if any(v.board[j] == -12 or (len(flags) == 1 and j in flags) for _, j in v.actions):
        return None
    # Do not even use the archive's proposal as a move ordering hint.
    order = v.actions[0]
    plan = route.start(v, order)
    if plan is None:
        return None
    coarse = route.start(v, order, precise=False)
    if coarse is not None and coarse.depth <= plan.depth:
        return None
    route_check.verify(plan)
    return plan.depth, coarse.depth if coarse else None


def select(entry):
    n, pair = entry
    for r in pair:
        mem = [Memory(private_setup(r["initial"], s), s, r["first"]) for s in (0, 1)]
        for t, event in enumerate(r["events"]):
            side = r["first"] ^ (t % 2)
            info = pick(mem[side].decision())
            if info:
                return {"index": n, "first": r["first"], "at": t, "depths": info}
            for m in mem:
                m.push(event)
    return None


def archive(path, seed, count):
    boards = chain.from_iterable(gate_positions.pairs(seed, count))
    with path.open() as f:
        for n, (b, line) in enumerate(zip(boards, islice(f, count), strict=True)):
            obj = json.loads(line)
            pair = obj["pair"]
            if obj["key"] != ["raw061", seed, n, 0] or len(pair) != 2:
                raise ValueError("wrong archive")
            for first, r in enumerate(pair):
                if (
                    r["initial"] != b
                    or r["first"] != first
                    or r["players"] != ["base", "base"]
                ):
                    raise ValueError("wrong seat or layout")
                replay(r)
            yield n, pair


def position(pair, entry):
    r = pair[entry["first"]]
    t = entry["at"]
    h = r["events"][:t]
    b = r["initial"]
    if not 0 <= t < len(r["events"]):
        raise ValueError("invalid handoff")
    side = r["first"] ^ (t % 2)
    if side:
        b = [-x for x in b[::-1]]
        h = [list(reverse(e)) for e in h]
    return b, r["first"] ^ side, h


def cases(source, seed, count, index):
    with index.open() as f:
        rows = [json.loads(line) for line in f]
    if [r["index"] for r in rows] != sorted({r["index"] for r in rows}):
        raise ValueError("duplicate or disordered pair")
    short = [r for r in rows if r["depths"][0] == 2][:32]
    longer = [r for r in rows if r["depths"][0] > 2][:48]
    table = {r["index"]: r for r in short + longer}
    for n, pair in archive(source, seed, count):
        if n in table:
            entry = table.pop(n)
            expected = select((n, pair))
            if (
                not expected
                or {**expected, "depths": list(expected["depths"])} != entry
            ):
                raise ValueError("incorrect handoff")
            yield entry, position(pair, entry)
    if table:
        raise ValueError("missing pairs")


def run(source, seed, count, output, workers):
    found = 0
    with output.open("x") as f, ProcessPoolExecutor(workers) as pool:
        for n, entry in enumerate(
            pool.map(select, archive(source, seed, count), chunksize=8), 1
        ):
            if entry:
                print(json.dumps(entry), file=f, flush=True)
                found += 1
            if n % 256 == 0:
                print(n, found, flush=True)
    print("pairs", count, "selected", found)


def inputs(p):
    p.add_argument("source", type=Path)
    p.add_argument("--seed", type=int, default=4500122)
    p.add_argument("--count", type=int, default=4096)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    inputs(p)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
