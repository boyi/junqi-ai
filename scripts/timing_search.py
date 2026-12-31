"""From-opening, double-seat counterfactual games with search on both sides."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import partition_check
from scripts import partition_eval as pe
from scripts import timing_sample as data

timing = data.timing
arena = pe.arena
KNOWN = {
    "135": (31, 32, 47, 71, 113, 125),
    "132": (5, 47, 70, 71, 84, 116, 160),
    "134b": (31, 64),
}


class Player:
    """One controller per game. A second defence also satisfies the first."""

    def __init__(self, base, decide):
        self.base = base
        self.actor = base.actor
        self.decide = decide
        self.bits = ""
        self.plans = []
        self.due = None
        self.follow = []

    def step(self, own, side, first, events, pending=None):
        a, post = self.base.step(own, side, first, events, pending)
        n = len(events)
        if len(self.bits) == 2 and not self.due:
            return a, post
        v = reconstruct(own, side, first, events)
        m = rotate(a, side)
        if self.due:
            new = pe.cover.finish(self.actor, v, m, self.due)
            self.follow.append((n, m, new))
            self.due = None
            if new != m:
                m, post = new, pending
        if len(self.bits) < 2 and pe.free(pending, n) and pe.free(post, n):
            c = timing.propose(self.actor, v, m)
            if c:
                defend = self.decide(self.actor, c, self.bits)
                self.plans.append(c)
                self.bits += "1" if defend else "0"
                if defend:
                    self.due = c
                    m = c.move
        return rotate(m, side), post


def match(job, decide):
    _, _, version, r = job
    both = []
    for seat in (0, 1):
        p = Player(pe.controller(version), decide)
        h, score = arena.play(p, r["board"], r["first"], seat)
        if score != arena.result(r["board"], r["first"], h):
            raise ValueError("wrong outcome")
        for c, bit in zip(p.plans, p.bits, strict=True):
            t = len(c.root.history)
            if tuple(h[t][1:3]) != (c.move if bit == "1" else c.old):
                raise ValueError("wrong action")
            if bit == "1" and score == 0 and len(h) <= t + 4:
                raise ValueError("lost during promised coverage")
        both.append((h, score, p.plans, p.bits, p.follow))
    if both[0] != both[1]:
        raise ValueError("rotation changed decision, promise or trajectory")
    return both[0]


def play(job, key):
    return match(job, lambda actor, c, prior: key[len(prior)] == "1")


def branch(c, base, h, score):
    t = len(c.root.history)
    if h[:t] != base[:t] or tuple(base[t][1:3]) != c.old or tuple(h[t][1:3]) != c.move:
        raise ValueError("different public fork")
    partition_check.guard(c.root, c.move)
    return {"at": t, "suffix": h[t:], "score": score}


@torch.no_grad()
def sample(job):
    group, i, version, r = job
    actor = pe.controller(version).actor
    own = private_setup(r["board"], 0)
    h = r["events"]
    row = {"group": group, "game": i, "base": r["score"], "nodes": {}, "lines": {}}
    proposals = data.scan(actor, own, r["first"], h)
    # Off-line scan is only a superset. An active plan may veto a move.
    start = next(proposals, None)
    if not start:
        return row
    h1, y1, plans, _, _ = play(job, "10")
    if not plans:
        if h1 != h:
            raise ValueError("changed control")
        return row
    c = plans[0]
    if c != start:
        for q in proposals:
            if q == c:
                break
        else:
            raise ValueError("unexpected intervention")
    row["nodes"][""] = data.describe(actor, c)
    row["lines"]["1"] = branch(c, h, h1, y1)
    if len(plans) > 1:
        h11, y11, q, _, _ = play(job, "11")
        if q != plans:
            raise ValueError("changed second decision")
        row["nodes"]["1"] = data.describe(actor, q[1])
        row["lines"]["11"] = branch(q[1], h1, h11, y11)
    if next(proposals, None):
        h01, y01, q, _, _ = play(job, "01")
        if not q or q[0] != c:
            raise ValueError("inconsistent first opportunity")
        if len(q) > 1:
            row["nodes"]["0"] = data.describe(actor, q[1])
            row["lines"]["01"] = branch(q[1], h, h01, y01)
        elif h01 != h:
            raise ValueError("different waiting line")
    return row


def jobs(runs, known):
    for job in pe.ev.jobs(pe.ev.datasets(runs)):
        g, i, *_ = job
        if not known or i in KNOWN[g]:
            yield job


def run(runs, output, workers, known):
    arena.search.setup()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for row in pool.map(sample, jobs(runs, known)):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if row["nodes"] or row["game"] % 32 == 0:
                print(row["group"], row["game"], len(row["nodes"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--known", action="store_true")
    run(**vars(p.parse_args()))
