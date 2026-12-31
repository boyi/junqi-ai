"""First conditional rescue per game. Share a run only for identical decisions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import partition_cover as cover
from scripts import route_eval as ev

arena = ev.arena


def controller(version):
    base, head = arena.controller(version)
    return arena.plan.Trial(base, "early", head).fresh()


def free(state, t):
    if state is None:
        return True
    if not isinstance(state, arena.search.State):
        return False
    p = state.base
    return not p or (p.inner is None and (p.until is None or p.until <= t))


def describe(c):
    return {
        "at": len(c.root.history),
        "old": list(c.old),
        "new": list(c.move),
        "risks": [asdict(r) for r in c.risks],
        "unavoidable": c.unavoidable,
        "holds_three": c.holds_three,
    }


class Player:
    """One instance per game. A diverted line never inherits a new base plan."""

    def __init__(self, base, mode, *, strategy=cover):
        self.strategy = strategy
        if mode not in strategy.MODES:
            raise ValueError("unknown policy")
        self.base = base
        self.actor = base.actor
        self.mode = mode
        self.offers = []
        self.change = None
        self.follow = None

    def step(self, own, side, first, events, pending=None):
        action, post = self.base.step(own, side, first, events, pending)
        t = len(events)
        if self.change:
            if t != len(self.change.root.history) + 2:
                return action, post
            v = reconstruct(own, side, first, events)
            old = rotate(action, side)
            new = cover.finish(self.actor, v, old, self.change)
            self.follow = (old, new)
            if new != old:
                return rotate(new, side), pending
            return action, post
        if free(pending, t) and free(post, t):
            v = reconstruct(own, side, first, events)
            option = self.strategy.propose(self.actor, v, rotate(action, side))
            if option:
                self.offers.append(option)
                if option.accept(self.mode):
                    self.change = option
                    return rotate(option.move, side), post
        return action, post


def screen(actor, own, first, h, *, strategy=cover):
    mem = Memory(own, 0, first)
    back = Memory(own[::-1], 1, first ^ 1)
    offers = {}
    for t, e in enumerate(h):
        if e[0] == 0:
            v = mem.decision()
            if v != back.decision():
                raise ValueError("private view differs on rotation")
            c = strategy.propose(actor, v, tuple(e[1:3]))
            if c:
                offers[t] = c
        mem.push(e)
        back.push(reverse(e))
    return offers


def play(version, r, mode, offers, *, strategy=cover):
    runs = []
    for seat in (0, 1):
        p = Player(controller(version), mode, strategy=strategy)
        h, score = arena.play(p, r["board"], r["first"], seat)
        for c in p.offers:
            if offers.get(len(c.root.history)) != c:
                raise ValueError("screen missed a decision")
        if not p.change:
            if (h, score) != (r["events"], r["score"]):
                raise ValueError("control changed")
        else:
            c = p.change
            t = len(c.root.history)
            if (
                h[:t] != r["events"][:t]
                or tuple(h[t][1:3]) != c.move
                or score != arena.result(r["board"], r["first"], h)
                or (score == 0 and len(h) <= t + 4)
                or (len(h) > t + 2) != (p.follow is not None)
            ):
                raise ValueError("invalid intervention")
        runs.append((p.offers, p.change, p.follow, h, score))
    if runs[0] != runs[1]:
        raise ValueError("rotated match disagrees")
    return runs[0]


@torch.no_grad()
def compare(job, *, strategy=cover, describe_plan=describe):
    g, i, version, r = job
    actor = arena.controller(version)[0].actor
    offers = screen(
        actor, private_setup(r["board"], 0), r["first"], r["events"], strategy=strategy
    )
    trials = {}
    todo = [m for m in strategy.MODES if any(c.accept(m) for c in offers.values())]
    while todo:
        mode = todo[0]
        seen, c, follow, h, score = play(version, r, mode, offers, strategy=strategy)
        same = [k for k in todo if all(q.accept(k) == q.accept(mode) for q in seen)]
        for k in same:
            todo.remove(k)
            if c:
                t = len(c.root.history)
                trials[k] = {"at": t, "follow": follow, "suffix": h[t:], "score": score}
    return {
        "group": g,
        "game": i,
        "offers": [describe_plan(c) for c in offers.values()],
        "trials": trials,
    }


def run(output, runs, workers, *, evaluate=compare):
    arena.search.setup()
    work = list(ev.jobs(ev.datasets(runs)))
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for n, (job, d) in enumerate(
            zip(work, pool.map(evaluate, work), strict=True), 1
        ):
            print(json.dumps(d, separators=(",", ":")), file=out, flush=True)
            if d["trials"]:
                print(
                    job[:2],
                    job[-1]["score"],
                    {k: (r["at"] + 1, r["score"]) for k, r in d["trials"].items()},
                    flush=True,
                )
            if n % 128 == 0:
                print(n, flush=True)
    print("done", len(work))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    ev.inputs(p)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
