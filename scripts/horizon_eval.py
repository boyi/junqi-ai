"""Replay sampled lines in opposite physical seats using separate memories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import settle
from scripts import outcome_search as runner
from scripts import outcome_seeds

audit = runner.audit


class Mirror:
    def __init__(self, first, h, v, q):
        self.first, self.h, self.q = first, h, q
        self.terminal = audit.mirror(first, h, v, q)

    def short(self, step, b, arm, events, leaves):
        branch = audit.Branch(
            b, self.first, self.h, self.q.move if arm else self.q.old, 1
        )
        extra = self.q.extra
        for ply in (1, 2):
            if branch.live():
                m, extra = step(
                    branch.decision(), ply, settle.search.DEPTH, bool(arm), extra
                )
                branch.step(m)
        u = branch.memory[1]
        x = (
            settle.value.vector(u.board[::-1], tuple(u.history), u.quiet)
            if branch.live()
            else branch.result()[1]
        )
        if tuple(map(tuple, branch.line)) != events or (x,) != leaves:
            raise ValueError("seat changed short search")

    def __call__(self, step, b, depth, events, leaves):
        branches = [
            audit.Branch(b, self.first, self.h, m, 1) for m in (self.q.old, self.q.move)
        ]
        extra = [self.q.extra] * 2
        for ply in range(1, depth + 1):
            for a, s in enumerate(branches):
                if s.live():
                    m, extra[a] = step(
                        s.decision(), ply, settle.LIMIT, bool(a), extra[a]
                    )
                    s.step(m)
            if ply % 2:
                continue
            states = [
                ([bool(e[3]) for e in s.line[1:]], not s.live()) for s in branches
            ]
            if settle.settled(ply, states) != (ply == depth):
                raise ValueError("seat changed stopping time")
        for i, s in enumerate(branches):
            u = s.memory[1]
            x = (
                settle.value.vector(u.board[::-1], tuple(u.history), u.quiet)
                if s.live()
                else s.result()[1]
            )
            if tuple(map(tuple, s.line)) != events[i] or x != leaves[i]:
                raise ValueError("seat changed line or evaluation input")


def rows(path):
    with path.open() as src:
        for line in src:
            g, r = json.loads(line)
            if (g["group"], g["game"]) != (r["group"], r["game"]):
                raise ValueError("different games")
            yield g, r


def forks(source):
    for g, r in rows(source):
        if "at" in r:
            t = r["at"]
            h = g["events"]
            old = tuple(h[t][1:3])
            if h[t][0] or list(old) != r["offer"]["old"]:
                raise ValueError("wrong decision")
            yield (
                (g["group"], g["game"]),
                private_setup(g["board"], 0),
                g["first"],
                h[:t],
                old,
            )


@torch.no_grad()
def evaluate(job):
    (key, own, f, h, old), seed, cold = job
    base = runner.ev.web.player
    nets, models = base.base.nets, runner.models["3"]
    v = reconstruct(own, 0, f, h)
    q = runner.outlast.propose(base.actor, v, old)
    if q is None:
        raise ValueError("no rescue")
    boards = settle.paired.sample(base.actor, nets, v, seed=seed)
    for b in (boards[0], boards[-1]):
        for args in audit.unchanged(v, b, f, h):
            u = reconstruct(*args)
            if (
                u != v
                or runner.outlast.propose(base.actor, u, old) != q
                or settle.paired.sample(base.actor, nets, u, seed=seed) != boards
            ):
                raise ValueError("hidden deployment changed decision inputs")
    start = perf_counter()
    args = (base.actor, nets, models, v, q, seed)
    result = settle.evaluate(*args, audit=Mirror(f, h, v, q))
    ms = round(1000 * (perf_counter() - start), 1)
    if cold:
        if result != settle.evaluate(*args, backwards=True):
            raise ValueError("different cold order")
        contact = settle.tempo.Contact(nets, models, seed)
        if contact(base.actor, v, q) != result.previous:
            raise ValueError("different 151 reference")
    return dict(
        group=key[0],
        game=key[1],
        at=len(h),
        seed=seed,
        offer=asdict(q),
        ms=ms,
        **asdict(result),
    )


def run(source, folder, output, workers, cold, repeat, cases):
    items = list(forks(source))
    if cases and set(cases) - {f"{x[0][0]}-{x[0][1]}" for x in items}:
        raise ValueError("case missing from archive")
    jobs = (
        (x, s, cold)
        for x in items
        if not cases or f"{x[0][0]}-{x[0][1]}" in cases
        for s in (outcome_seeds.SEEDS if repeat else [settle.search.SEED])
    )
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=runner.setup, initargs=(folder,)
        ) as pool,
    ):
        n = 0
        for n, r in enumerate(pool.map(evaluate, jobs), 1):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            if n % 8 == 0:
                print(n, flush=True)
        if not n:
            raise ValueError("no forks")
        print("verified", n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "folder", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--cases", nargs="+")
    run(**vars(p.parse_args()))
