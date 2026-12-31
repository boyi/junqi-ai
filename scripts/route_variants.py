"""Vary compatible armies after committing to a single masked attack."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from random import Random

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import route_attack as route
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from scripts import route_cases, route_check, route_pressure, route_report

arena = route_report.arena


class Resume:
    def __init__(self, player, state, t):
        self.player = player
        self.actor = player.actor
        self.state = state
        self.t = t

    def step(self, own, side, first, events, state):
        if len(events) == self.t:
            state = self.state
        return self.player.step(own, side, first, events, state)


def public(v):
    # Drop the friendly rank appended to each private history entry.
    return [list(e[:4] + e[5:]) for e in v.history]


@lru_cache(None)
def restore(v, first, seat):
    base, _ = arena.controller("119")
    h = public(v)
    own = private_setup(opening(v), 0)
    if seat:
        own = own[::-1]
        h = [list(reverse(e)) for e in h]
    state = None
    for k in range(first, len(h), 2):
        m, state = base.step(own, seat, first ^ seat, h[:k], state)
        if m != tuple(h[k][1:3]):
            raise ValueError("prefix changed during restoration")
    return state


def draws(view, n, seed):
    rng = Random(seed)
    sampler = Sampler(Evidence(view.history, stable_sampling=True), [[1] * 12] * 25)
    for _ in range(n):
        b = opening(view)
        for cell, rank in sampler.draw(rng).items():
            b[cell] = -rank
        if Simulation(b, view.history).decision() != view:
            raise ValueError("different public prefix")
        yield b


@torch.no_grad()
def play_army(job):
    i, j, first, b, old, proof = job
    v = proof.root
    h = public(v)
    t = len(h)
    base, _ = arena.controller("119")
    record = {"game": i, "draw": j}
    for label in ("base", "route"):
        outcomes = []
        for seat in (0, 1):
            state = restore(v, first, seat)
            player = base if label == "base" else route.Player(base)
            line, score = arena.play(Resume(player, state, t), b, first, seat, prefix=h)
            if line[:t] != h or arena.result(b, first, line) != score:
                raise ValueError("different prefix or score")
            if label == "base":
                if tuple(line[t][1:3]) != old:
                    raise ValueError("control changed")
            else:
                if player.proof != proof or score != 1:
                    raise ValueError("different proof or lost win")
                route_report.verify_path(private_setup(b, 0), first, line, proof)
            outcomes.append((line[t:], score))
        if outcomes[0] != outcomes[1]:
            raise ValueError("different physical seat")
        record[label] = outcomes[0]
    return record


def jobs(source, count):
    data, _ = arena.rows(source, "129")
    for i, t in ((89, 50), (60, 77)):
        r = data[i - 1]
        first, h = r["first"], r["events"]
        v = reconstruct(private_setup(r["board"], 0), 0, first, h[:t])
        old = tuple(h[t][1:3])
        proof = route.start(v, old)
        route_check.verify(proof)
        boards = list(draws(v, count, 13101 + i))
        print(i, "unique openings", len(set(map(tuple, boards))), flush=True)
        for j, b in enumerate(boards, 1):
            yield i, j, first, b, old, proof


def pressure_jobs(source, index, results, count):
    """Separate diagnostic, conditional on an actual line change at handoff."""
    with results.open() as f:
        rows = list(map(json.loads, f))
    cases = route_cases.cases(source, 4500122, 4096, index)
    for (entry, (board, first, h)), row in zip(cases, rows, strict=True):
        if not all(row[k] == v for k, v in entry.items()):
            raise ValueError("handoff mismatch")
        a, z = (row["results"][k] for k in ("base", "route"))
        if a["suffix"] == z["suffix"] or z["start"] != len(h):
            continue
        i = entry["index"] + 1
        v = reconstruct(private_setup(board, 0), 0, first, h)
        old = tuple(a["suffix"][0][1:3])
        proof = route.start(v, old)
        route_check.verify(proof)
        for j, b in enumerate(draws(v, count, 13102 + i), 1):
            yield i, j, first, b, old, proof


@torch.no_grad()
def handoff(job):
    i, j, first, b, old, proof = job
    h = public(proof.root)
    d = {m: route_pressure.branch(m, b, first, h) for m in ("base", "loose", "route")}
    if (
        tuple(d["base"]["suffix"][0][1:3]) != old
        or d["route"]["start"] != len(h)
        or d["route"]["score"] != 1
    ):
        raise ValueError("different handoff")
    route_report.verify_path(
        private_setup(b, 0), first, h + d["route"]["suffix"], proof
    )
    return {"pair": i, "draw": j, "results": d}


def run(source, output, workers, count, pressure):
    if count < 1:
        raise ValueError("positive count required")
    arena.search.setup()
    work = pressure_jobs(source, *pressure, count) if pressure else jobs(source, count)
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for d in pool.map(handoff if pressure else play_army, work):
            print(json.dumps(d), file=f, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--pressure", type=Path, nargs=2, metavar=("INDEX", "HANDOFFS"))
    run(**vars(p.parse_args()))
