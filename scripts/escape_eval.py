"""Last-piece decisions from the opening, both physical seats, with an optional 137 control."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import escape_plan as plan
from scripts import value_report as ev

report = ev.report
search = report.search
arena = report.arena
policy = lru_cache(maxsize=1)(ev.train.policy)


def describe(p):
    return {
        "at": len(p.root.history),
        "old": p.old.move,
        "move": p.new.move,
        "before": p.old.stats(),
        "after": p.new.stats(),
        "cause": p.cause,
    }


class Player:
    def __init__(self, net=None, wide=True, veto=False):
        self.raw = search.pe.controller("119")
        self.actor = self.raw.actor
        self.base = (
            search.Player(self.raw, lambda actor, c, prior: net.choose(c))
            if net
            else None
        )
        self.plans = []
        self.follow = []
        self.due = None
        self.wide = wide
        self.veto = veto

    def step(self, own, seat, first, h, pending=None):
        n = len(h)
        if self.due:
            p, self.due = self.due, None
            # Finish our prior plan before considering a new optional alarm.
            a, post = self.raw.step(own, seat, first, h, pending)
            old = rotate(a, seat)
            v = reconstruct(own, seat, first, h)
            move = plan.follow(self.actor, v, old, p)
            self.follow.append((n, old, move))
            return rotate(move, seat), post if move == old else pending
        prior = self.base and self.base.due
        a, post = (self.base or self.raw).step(own, seat, first, h, pending)
        if (
            prior
            or (self.base and self.base.due)
            or not search.pe.free(pending, n)
            or not search.pe.free(post, n)
        ):
            return a, post
        v = reconstruct(own, seat, first, h)
        p = plan.propose(self.actor, v, rotate(a, seat), wide=self.wide)
        if p and not (self.veto and plan.refuted(p)):
            self.plans.append(p)
            self.due = p
            return rotate(p.new.move, seat), post
        return a, post


def scan(actor, own, first, h, wide):
    mem, back = Memory(own, 0, first), Memory(own[::-1], 1, first ^ 1)
    for t, e in enumerate(h):
        if not e[0]:
            v = mem.decision()
            if v != back.decision():
                raise ValueError("changed private information")
            if plan.propose(actor, v, tuple(e[1:3]), wide=wide):
                return t
        mem.push(e)
        back.push(reverse(e))
    return None


def control(job, row, net):
    r = job[-1]
    key = ev.select(ev.estimates(job, row, {"tuned": net}), "tuned") if net else "00"
    h = ev.data.path(r["events"], row, key) if net else r["events"]
    score = ev.data.outcome(row, key) if net else r["score"]
    if score != arena.result(r["board"], r["first"], h):
        raise ValueError("wrong control")
    return h, score, key


def play(b, first, net, wide, veto):
    outputs = []
    for seat in (0, 1):
        p = Player(net, wide, veto)
        h, y = arena.play(p, b, first, seat)
        if y != arena.result(b, first, h):
            raise ValueError("wrong result")
        for q in p.plans:
            t = len(q.root.history)
            if tuple(h[t][1:3]) != q.new.move:
                raise ValueError("different first step")
            if len(h) > t + 2:
                allowed = q.new.replies.get(tuple(map(tuple, h[t : t + 2])))
                if allowed and tuple(h[t + 2][1:3]) not in allowed:
                    raise ValueError("dropped public continuation")
        if p.base:
            for q, bit in zip(p.base.plans, p.base.bits, strict=True):
                t = len(q.root.history)
                if bit == "1" and (
                    tuple(h[t][1:3]) != q.move or (not y and len(h) <= t + 4)
                ):
                    raise ValueError("dropped guard commitment")
        outputs.append((h, y, p.plans, p.follow))
    if outputs[0] != outputs[1]:
        raise ValueError("rotation changed choices or outcomes")
    return outputs[0]


@torch.no_grad()
def replay(case):
    (job, row), weights, wide, veto = case
    group, i, version, r = job
    if version != "119":
        raise ValueError("unexpected baseline")
    b, first = r["board"], r["first"]
    net = policy(weights) if weights else None
    h, score, key = control(job, row, net)
    result = {
        "group": group,
        "game": i,
        "key": key,
        "base": score,
        "score": score,
        "plans": [],
    }
    if veto:
        result["veto"] = True
    start = scan(
        search.pe.controller(version).actor, private_setup(b, 0), first, h, wide
    )
    if start is None:
        return result
    line, y, plans, follow = play(b, first, net, wide, veto)
    if plans:
        t = len(plans[0].root.history)
        if t < start or h[:t] != line[:t] or tuple(h[t][1:3]) != plans[0].old.move:
            raise ValueError("wrong public fork")
        result.update(
            score=y, suffix=line[t:], plans=list(map(describe, plans)), follow=follow
        )
    elif h != line:
        raise ValueError("baseline drift")
    return result


def jobs(runs, tree):
    if tree:
        yield from report.strong(runs, tree)
    else:
        for job in search.jobs(runs, False):
            yield job, None


def run(runs, tree, weights, output, workers, narrow, veto):
    if bool(tree) != bool(weights):
        raise ValueError("supply tree and weights together")
    arena.search.setup()
    cases = ((item, weights, not narrow, veto) for item in jobs(runs, tree))
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for row in pool.map(replay, cases):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if row["plans"] or row["game"] % 16 == 0:
                print(
                    row["group"],
                    row["game"],
                    row["base"],
                    row["score"],
                    len(row["plans"]),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", nargs=2, action="append", required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--tree", type=Path)
    p.add_argument("--narrow", action="store_true")
    p.add_argument("--veto", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
