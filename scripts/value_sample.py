"""Make supervised positions and matched action pairs from replayed games."""

import argparse
from pathlib import Path
from random import Random

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import rail_value as rv
from scripts import timing_report as report

data = report.data
PRETRAIN = (4500122, 12288)
BRANCH = ((4500122, 2048), (4500136, 1024), (4502136, 1024))
TEST = (4500137, 1024)


def labels(score, h, t):
    soon = len(h) - t <= 8 and h[-1][3] == 4
    return score, int(soon and h[-1][0] == 0), int(soon and h[-1][0] == 1)


def ordinary(r, rng):
    b, first, h = r["initial"], r["first"], r["events"]
    score = report.arena.result(b, first, h)
    own = private_setup(b, 0)
    mem, back = Memory(own, 0, first), Memory(own[::-1], 1, first ^ 1)
    turns = list(range(first, len(h), 2))
    picks = set(rng.sample(turns, min(len(turns), 5)))
    for t, e in enumerate(h):
        if t in picks:
            v = mem.decision()
            if v != back.decision():
                raise ValueError("different seat")
            yield (
                rv.position(v),
                [rv.action(v, tuple(e[1:3]), False)],
                [labels(score, h, t)],
            )
        mem.push(e)
        back.push(reverse(e))


def before(own, first, h, row, k):
    parent = data.path(h, row, k + "0") if k else h
    t = row["nodes"][k]["at"]
    v = reconstruct(own, 0, first, parent[:t])
    if v != reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, parent[:t]))):
        raise ValueError("different seat")
    return v


def paired(r, row):
    """Q at each node with no further optional interventions after this one."""
    h = r["events"]
    own = private_setup(r["board"], 0)
    for k, node in row["nodes"].items():
        t = node["at"]
        v = before(own, r["first"], h, row, k)
        a, y = [], []
        for bit, name in enumerate(("old", "move")):
            key = (k + str(bit)).ljust(2, "0")
            line = data.path(h, row, key)
            if line[t][1:3] != node[name]:
                raise ValueError("different action at fork")
            a.append(rv.action(v, tuple(node[name]), bit))
            y.append(labels(data.outcome(row, key), line, t))
        yield rv.position(v), a, y


class Samples:
    def __init__(self, limit, width):
        self.x = torch.empty(limit, 60, 5, dtype=torch.uint8)
        self.a = torch.empty(limit, width, 3, dtype=torch.long)
        self.y = torch.empty(limit, width, 3)
        self.n = 0

    def add(self, examples):
        for x, a, y in examples:
            self.x[self.n] = torch.tensor(x, dtype=torch.uint8)
            self.a[self.n] = torch.tensor(a)
            self.y[self.n] = torch.tensor(y)
            self.n += 1

    def save(self, output):
        print("examples", self.n, "targets", self.y[: self.n].mean(0), flush=True)
        with output.open("xb") as f:
            torch.save(tuple(z[: self.n].clone() for z in (self.x, self.a, self.y)), f)


def run(output, raw, pairs, workers):
    if bool(raw) == bool(pairs):
        raise ValueError("choose raw games or paired forks")
    if raw:
        seed, n = PRETRAIN
        samples = Samples(n * 10, 1)
        rng = Random(137)
        for i, r in data.plain.jobs(raw, n, seed):
            samples.add(ordinary(r, rng))
            if (i + 1) % 2048 == 0:
                print(i + 1, samples.n, flush=True)
    else:
        report.arena.search.setup()
        samples = Samples(6 * sum(n for _, n in BRANCH), 2)
        groups = []
        for (pos, path), (seed, n) in zip(pairs, BRANCH, strict=True):
            items = list(report.quick(pos, path, seed, n))
            _, _, seen = report.checked(items, workers)
            groups.append(seen)
            for job, row in items:
                samples.add(paired(job[-1], row))
            print(seed, samples.n, flush=True)
        report.separate(*groups)
    samples.save(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--pairs", type=Path, nargs=2, action="append")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
