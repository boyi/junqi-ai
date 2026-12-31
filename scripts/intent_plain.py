"""Transfer the observer to 061 without search. One decision per game."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import islice
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from scripts import gate_positions, rail_check
from scripts import intent_eval as ev
from scripts.check_draws import choose

arena = ev.arena
intent = ev.intent


class Continue:
    """Only the opponent model used to read the last move searches."""

    def __init__(self, actor, c, save):
        self.actor = copy(actor)
        del self.actor.search
        self.c = c
        self.save = save
        self.follow = None

    def step(self, own, seat, first, events, pending):
        v = reconstruct(own, seat, first, events)
        t = len(events) - len(self.c.root.history)
        if t == 0:
            if self.c.root != v:
                raise ValueError("different seat observation")
            m = self.c.move if self.save else self.c.old
        else:
            m = choose(self.actor, v)
            if t == 2 and self.save:
                corrected = ev.pe.cover.finish(self.actor, v, m, self.c)
                self.follow = m, corrected
                m = corrected
        return rotate(m, seat), None


def draw(actor, c, r, save):
    t = len(c.root.history)
    pairs = []
    for seat in (0, 1):
        p = Continue(actor, c, save)
        line, score = arena.play(
            p, r["initial"], r["first"], seat, prefix=r["events"][:t]
        )
        if (
            line[:t] != r["events"][:t]
            or tuple(line[t][1:3]) != (c.move if save else c.old)
            or score != arena.result(r["initial"], r["first"], line)
            or (save and score == 0 and len(line) <= t + 4)
        ):
            raise ValueError("unexpected branch")
        pairs.append((line, score, p.follow))
    if pairs[0] != pairs[1]:
        raise ValueError("rotation changed continuation")
    line, score, follow = pairs[0]
    return {"at": t, "suffix": line[t:], "score": score, "follow": follow}


def first_alarm(actor, own, first, h):
    mem = Memory(own, 0, first)
    back = Memory(own[::-1], 1, first ^ 1)
    for e in h:
        if e[0] == 0:
            v = mem.decision()
            if v != back.decision():
                raise ValueError("rotation changed what we know")
            c = intent.propose(actor, v, tuple(e[1:3]))
            if c:
                return c
        mem.push(e)
        back.push(reverse(e))


def jobs(source, count, seed=4500122):
    with source.open() as f:
        for g, group in enumerate(gate_positions.pairs(seed, count)):
            for j, b in enumerate(group):
                d = json.loads(next(f))
                n = 32 * g + j
                if d["key"] != ["raw061", seed, n, 0] or len(d["pair"]) != 2:
                    raise ValueError("misaligned pair")
                for first, r in enumerate(d["pair"]):
                    if (
                        r["initial"] != b
                        or r["first"] != first
                        or r["players"] != ["base", "base"]
                    ):
                        raise ValueError("unexpected army or player")
                    yield 2 * n + first, r


@torch.no_grad()
def compare(job):
    i, r = job
    actor = ev.pe.controller("119").actor
    own = private_setup(r["initial"], 0)
    c = first_alarm(actor, own, r["first"], r["events"])
    score = arena.result(r["initial"], r["first"], r["events"])
    row = {"game": i, "original": score}
    if not c:
        return row
    base = draw(actor, c, r, False)
    defence = draw(actor, c, r, True)
    army = r["initial"]
    rail_check.verify(c, army)
    at = ev.pe.cover.Evidence(c.root.history).at
    row.update(
        offer=ev.describe(c),
        base=base,
        defence=defence,
        labels=[int(army[at[x.source]] == -1) for x in c.readings],
    )
    return row


def run(source, count, output, workers, skip=0):
    if skip < 0 or count <= 0 or skip % 32 or count % 32:
        raise ValueError("expected whole blocks")
    cases = islice(jobs(source, count + skip), 2 * skip, None)
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for i, row in enumerate(pool.map(compare, cases, chunksize=4)):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if i % 128 == 127:
                print(i + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--skip", type=int, default=0)
    run(**vars(p.parse_args()))
