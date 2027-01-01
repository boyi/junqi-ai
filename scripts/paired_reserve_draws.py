"""Freeze public fork inputs and audit paired simulations with a second referee."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import outlast
from junqi.search import paired_reserve as policy
from junqi.search.evidence import Evidence
from scripts.branch_audit import unchanged
from scripts.entry_pairs import Branch
from scripts.outlast_eval import ev


def forks(source, pairs):
    """Strip everything except the observation and the original proposal."""
    with source.open() as a, pairs.open() as b:
        for g, r in zip(map(json.loads, a), map(json.loads, b), strict=True):
            if any(g[k] != r[k] for k in ("group", "game")):
                raise ValueError("wrong game")
            if "at" in r:
                t = r["at"]
                old = tuple(g["events"][t][1:3])
                if g["events"][t][0] != 0 or list(old) != r["offer"]["old"]:
                    raise ValueError("wrong proposal")
                yield (
                    (r["group"], r["game"]),
                    private_setup(g["board"], 0),
                    g["first"],
                    g["events"][:t],
                    old,
                )


def mirror(first, prefix, v, q):
    def verify(step, b, depth, protect, r, line):
        # Rebuild both players' memories and the board in the opposite seat.
        alternate = Branch(b, first, prefix, q.move if protect else q.old, 1)
        extra = q.extra
        short = False
        while alternate.live():
            u = alternate.decision()
            ply = len(alternate.line)
            if ply in (2, 4) and len({i for i, _ in u.actions}) < 2:
                short = True
            m, extra = step(u, ply, depth, protect, extra)
            alternate.step(m)
        events, y = alternate.result()
        back = tuple(map(tuple, events))
        if back != line or policy.result(v, back, y, short) != r:
            raise ValueError("seat changed simulation")

    return verify


def encode(rows):
    return [[a.score, b.score, a.depleted, a.taken, a.reply, b.reply] for a, b in rows]


@torch.no_grad()
def evaluate(job, *, cold=False):
    key, own, first, h, old = job
    base = ev.web.player
    v = reconstruct(own, 0, first, h)
    q = outlast.propose(base.actor, v, old)
    if not q:
        raise ValueError("no public alternative")
    nets = base.base.nets
    boards = policy.sample(base.actor, nets, v)
    for b in (boards[0], boards[-1]):
        for args in unchanged(v, b, first, h):
            u = reconstruct(*args)
            if (
                outlast.propose(base.actor, u, old) != q
                or policy.sample(base.actor, nets, u) != boards
            ):
                raise ValueError("unseen ranks or seat affect sample")
    start = perf_counter()
    checked = mirror(first, h, v, q)
    lines = []

    def check(step, b, depth, protect, result, line):
        checked(step, b, depth, protect, result, line)
        if cold:
            lines.append(line)

    sims = policy.simulate(base.actor, nets, v, q, audit=check)
    ms = round((perf_counter() - start) * 1000, 1)
    if cold:
        # Opposite ordering, fresh caches. No outcome is used for sampling.
        for depth in reversed(sims):
            step = policy.policy(base.actor)
            for b, row in zip(reversed(boards), reversed(sims[depth]), strict=True):
                for protect in (True, False):
                    if policy.play(step, v, q, b, depth, protect) != (
                        row[protect],
                        lines.pop(),
                    ):
                        raise ValueError("order influenced policy")
    at = sorted(Evidence(v.history).at.values())
    return {
        "group": key[0],
        "game": key[1],
        "at": len(h),
        "offer": asdict(q),
        "formations": len(set(map(tuple, boards))),
        "remaining": len({tuple(b[i] for i in at) for b in boards}),
        "ms": ms,
        "fast": encode(sims[0]),
        "searched": encode(sims[policy.DEPTH]),
    }


def job(item):
    args, cold = item
    return evaluate(args, cold=cold)


def run(source, pairs, output, workers, cold):
    counts = Counter()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        jobs = ((x, cold) for x in forks(source, pairs))
        for i, r in enumerate(pool.map(job, jobs), 1):
            counts[r["group"]] += 1
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            if i % 8 == 0:
                print(i, flush=True)
    if not counts:
        raise ValueError("no qualifying positions")
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "pairs", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cold", action="store_true")
    run(**vars(parser.parse_args()))
