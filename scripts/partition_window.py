"""Secondary test: extend the defensive window when the original threat retreats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import partition_eval as pe

arena = pe.arena
cover = pe.cover


def extend(actor, v, old):
    """Prefer preserving three enemy turns of cover. Never enforce a retreat."""
    d = cover.Defence(v)
    if d.guard.forced or d.guard.danger or old in d.guard.probes:
        return old
    if d.check([old], 3, True):
        return old
    held = d.check(v.actions, 2, True)
    if not held:
        return old
    safe = cover.screen(v, old, held)
    if not safe:
        return old
    candidates = d.check(sorted(safe), 3, True)
    if not candidates:
        return old
    return cover.pick(actor, v, candidates)


class Player(pe.Player):
    def __init__(self, base, *, mode="belief", strategy=cover):
        super().__init__(base, mode, strategy=strategy)
        self.adjustments = []
        self.until = 0
        self.reset = None

    def step(self, own, side, first, events, pending=None):
        m, post = super().step(own, side, first, events, pending)
        t = len(events)
        if t < self.until:
            remaining = (self.until - t) // 2
            v = reconstruct(own, side, first, events)
            d = cover.Defence(v)
            old = rotate(m, side)
            if not d.check([old], remaining, True):
                held = d.check(v.actions, remaining, True)
                if not held:
                    raise ArithmeticError("cannot continue a promised defence")
                new = cover.pick(self.actor, v, held & d.guard.allowed or held)
                self.adjustments.append((t, old, new, remaining))
                m, post = rotate(new, side), self.reset
        if (
            not self.change
            or not 2 <= t - len(self.change.root.history) <= 8
            or not pe.free(pending, t)
            or not pe.free(post, t)
        ):
            return m, post
        v = reconstruct(own, side, first, events)
        old = rotate(m, side)
        new = extend(self.actor, v, old)
        if new == old:
            return m, post
        self.adjustments.append((t, old, new, 3))
        self.until = t + 6
        self.reset = post
        return rotate(new, side), post


def chains(line, steps):
    """A promised reply can be improved again before the actual move."""
    changed = {}
    for t, old, new, depth in steps:
        old, new = tuple(old), tuple(new)
        if t < 0 or t >= len(line) or (changed and t < next(reversed(changed))):
            raise ValueError("misordered adjustment")
        group = changed.setdefault(t, [])
        if group and (group[-1][1] != old or group[-1][2] not in (1, 2) or depth != 3):
            raise ValueError("broken adjustment chain")
        group.append((old, new, depth))
    for t, group in changed.items():
        if group[-1][1] != tuple(line[t][1:3]):
            raise ValueError("unexpected final move")
    return changed


def candidates(r, actor, *, mode="belief", strategy=cover):
    offers = pe.screen(
        actor, private_setup(r["board"], 0), r["first"], r["events"], strategy=strategy
    )
    return {t: c for t, c in offers.items() if c.accept(mode)}


@torch.no_grad()
def compare(job, *, mode="belief", strategy=cover):
    g, i, version, r = job
    active = candidates(r, pe.controller(version).actor, mode=mode, strategy=strategy)
    record = {"group": g, "game": i}
    if not active:
        return record
    both = []
    for seat in (0, 1):
        p = Player(pe.controller(version), mode=mode, strategy=strategy)
        line, score = arena.play(p, r["board"], r["first"], seat)
        if not p.change:
            if (line, score) != (r["events"], r["score"]):
                raise ValueError("changed control")
        else:
            t = len(p.change.root.history)
            if (
                active[t] != p.change
                or line[:t] != r["events"][:t]
                or tuple(line[t][1:3]) != p.change.move
                or (score == 0 and len(line) <= t + 4)
                or score != arena.result(r["board"], r["first"], line)
            ):
                raise ValueError("invalid follow-through")
            for at, group in chains(line, p.adjustments).items():
                if score == 0 and len(line) <= at + group[-1][2] * 2:
                    raise ValueError("lost protected window")
            record.update(at=t, suffix=line[t:], score=score, adjustments=p.adjustments)
        both.append((p.change, p.follow, p.adjustments, line, score))
    if both[0] != both[1]:
        raise ValueError("rotation changed a continuation")
    return record


def run(runs, output, workers):
    arena.search.setup()
    jobs = list(pe.ev.jobs(pe.ev.datasets(runs)))
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for n, row in enumerate(pool.map(compare, jobs), 1):
            print(json.dumps(row), file=f, flush=True)
            if "at" in row:
                print(
                    row["group"],
                    row["game"],
                    row["score"],
                    row["adjustments"],
                    flush=True,
                )
            if n % 128 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
