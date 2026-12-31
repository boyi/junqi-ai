"""Paired terminal scores at both decisions. The second alarm depends on the first."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import rail_timing as timing
from scripts import intent_plain as plain

arena = plain.arena


def scan(actor, own, first, h, start=0):
    mem, back = Memory(own, 0, first), Memory(own[::-1], 1, first ^ 1)
    for t, e in enumerate(h):
        if t >= start and e[0] == 0:
            v = mem.decision()
            if back.decision() != v:
                raise ValueError("seat changed observation")
            c = timing.propose(actor, v, tuple(e[1:3]))
            if c:
                yield c
        mem.push(e)
        back.push(reverse(e))


def describe(actor, c):
    return {
        "at": len(c.root.history),
        "old": c.old,
        "move": c.move,
        "signals": [asdict(x) for x in c.signals],
        "x": timing.features(actor, c),
    }


def path(h, row, key):
    if len(key) != 2 or set(key) - set("01"):
        raise ValueError("invalid action sequence")
    for k in (key[0], key):
        if k in row["lines"]:
            b = row["lines"][k]
            h = h[: b["at"]] + b["suffix"]
    return h


def outcome(row, key):
    if len(key) != 2 or set(key) - set("01"):
        raise ValueError("invalid action sequence")
    b = row["lines"].get(key) or row["lines"].get(key[0])
    return b["score"] if b else row["base"]


@torch.no_grad()
def sample(job):
    i, r = job
    actor = plain.ev.pe.controller("119").actor
    own = private_setup(r["initial"], 0)
    h = r["events"]
    base = arena.result(r["initial"], r["first"], h)
    row = {"game": i, "base": base, "nodes": {}, "lines": {}}
    c = next(scan(actor, own, r["first"], h), None)
    if c is None:
        return row
    t = len(c.root.history)
    row["nodes"][""] = describe(actor, c)
    # Both physical seats must reproduce the saved network-only control.
    control = plain.draw(actor, c, r, False)
    if control["score"] != base or control["suffix"] != h[t:]:
        raise ValueError("different control continuation")
    row["lines"]["1"] = plain.draw(actor, c, r, True)
    for key in ("0", "1"):
        branch = path(h, row, key + "0")
        q = next(scan(actor, own, r["first"], branch, t + 2), None)
        if q:
            row["nodes"][key] = describe(actor, q)
            row["lines"][key + "1"] = plain.draw(
                actor, q, {**r, "events": branch}, True
            )
    return row


def run(source, output, count, seed, workers):
    games = plain.jobs(source, count, seed)
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        active = nodes = 0
        for i, row in enumerate(pool.map(sample, games, chunksize=4), 1):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            active += bool(row["nodes"])
            nodes += len(row["nodes"])
            if i % 128 == 0:
                print(i, active, nodes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
