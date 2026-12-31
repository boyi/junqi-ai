"""Post-hoc test on searched games: protect the last mover at every opportunity."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search.last_mobile import protect
from scripts import value_report as ev

report = ev.report
search = report.search


def first_change(own, first, h):
    mem, back = Memory(own, 0, first), Memory(own[::-1], 1, first ^ 1)
    for t, e in enumerate(h):
        if not e[0]:
            v = mem.decision()
            if v != back.decision():
                raise ValueError("different seat")
            a = tuple(e[1:3])
            if protect(v, a) != a:
                return t
        mem.push(e)
        back.push(reverse(e))
    return None


class Escape:
    def __init__(self, model):
        self.base = search.Player(
            search.pe.controller("119"), lambda actor, c, prior: model.choose(c)
        )
        self.actor = self.base.actor
        self.changes = []

    def step(self, own, side, first, events, pending=None):
        due = self.base.due
        a, post = self.base.step(own, side, first, events, pending)
        t = len(events)
        if (
            due
            or self.base.due
            or not search.pe.free(pending, t)
            or not search.pe.free(post, t)
        ):
            return a, post
        v = reconstruct(own, side, first, events)
        old = rotate(a, side)
        new = protect(v, old)
        if old != new:
            self.changes.append((t, old, new))
        return rotate(new, side), post


@torch.no_grad()
def replay(case):
    (job, row), weights = case
    _, i, version, r = job
    if version != "119":
        raise ValueError("unexpected opponent")
    net = ev.train.policy(weights)
    key = ev.select(ev.estimates(job, row, {"tuned": net}), "tuned")
    control = ev.data.path(r["events"], row, key)
    score = ev.data.outcome(row, key)
    if score != report.arena.result(r["board"], r["first"], control):
        raise ValueError("wrong control")
    start = first_change(private_setup(r["board"], 0), r["first"], control)
    result = {"game": i, "key": key, "base": score, "score": score, "changes": []}
    if start is None:
        return result
    outputs = []
    for seat in (0, 1):
        player = Escape(net)
        h, y = report.arena.play(player, r["board"], r["first"], seat)
        if y != report.arena.result(r["board"], r["first"], h):
            raise ValueError("wrong score")
        for plan, bit in zip(player.base.plans, player.base.bits, strict=True):
            t = len(plan.root.history)
            if bit == "1" and (
                tuple(h[t][1:3]) != plan.move or (not y and len(h) <= t + 4)
            ):
                raise ValueError("broken promise")
        outputs.append((h, y, player.changes, player.base.bits))
    if outputs[0] != outputs[1]:
        raise ValueError("swapping seats changed the game")
    h, y, changes, _ = outputs[0]
    if changes:
        t, old, new = changes[0]
        if (
            t < start
            or h[:t] != control[:t]
            or tuple(control[t][1:3]) != old
            or tuple(h[t][1:3]) != new
        ):
            raise ValueError("different fork")
        result.update(changes=changes, score=y, suffix=h[t:])
    elif h != control:
        raise ValueError("different replay")
    return result


def run(weights, held, output, workers):
    report.arena.search.setup()
    items = report.strong([("137", held[0])], held[1])
    cases = [(pair, weights) for pair in items]
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=report.arena.search.setup) as pool,
    ):
        for row in pool.map(replay, cases):
            print(json.dumps(row), file=f, flush=True)
            if row["changes"]:
                print(
                    row["game"],
                    row["base"],
                    row["score"],
                    len(row["changes"]),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--held", type=Path, nargs=2, required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
