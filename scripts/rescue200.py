"""Audit both full orientations and replay every prospective certificate in context."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import axis, axis_defence
from junqi.search.reflection import flip, reflected
from scripts import paired200, relay_trial
from scripts.paired200 import games, player


def first(own, f, h):
    mem = Memory(own, 0, f)
    for k, e in enumerate(h):
        if not e[0] and axis_defence.options(mem.decision(), tuple(e[1:3])):
            return k
        mem.push(e)


class Record:
    def __init__(self):
        self.engine = axis_defence.Player(player())
        self.edits = []

    def step(self, own, s, f, h, pending=None):
        m, post = self.engine.step(own, s, f, h, pending)
        if isinstance(post, axis_defence.Cover):
            self.edits.append((len(h), rotate(m, s), pending, post))
        return m, post


def run(job):
    key, b, r = job
    _, f, turned = key
    target = flip(b) if turned else b
    h = r["events"]
    t = first(private_setup(target, 0), f, reflected(h) if turned else h)
    row = {"key": key, "score": r["score"], "changes": []}
    if t is None:
        return row

    def make():
        select = axis.opposite if turned else axis.native
        return axis.Player(Record(), select), player()

    line, z, p, w = games.verified(b, f, make)
    actor = p[0].base
    if actor.edits != w[0].base.edits:
        raise ValueError("different plans")
    if not actor.edits:
        if (line, z) != (h, r["score"]):
            raise ValueError("changed reference")
        return row
    k = actor.edits[0][0]
    if k < t or h[:k] != line[:k] or h[k] == line[k]:
        raise ValueError("unexplained change")
    for edit in actor.edits:
        relay_trial.check(edit, target, f, actor.engine)
        row["changes"].append((edit[0] + 1, edit[3].depth + 1))
    print(key, row["changes"], len(h), len(line), r["score"], z, flush=True)
    return dict(row, score=z, tail=line[k:])


def summary(source, output):
    c = Counter()
    with output.open() as src:
        for (key, b, r), q in zip(
            paired200.read(source), map(json.loads, src), strict=True
        ):
            if q["key"] != list(key):
                raise ValueError("different case")
            changes = q["changes"]
            y = q["score"]
            c["checked"] += 1
            if not changes:
                if y != r["score"] or "tail" in q:
                    raise ValueError("changed score")
                continue
            old = r["events"]
            k = changes[0][0] - 1
            line = old[:k] + q["tail"]
            if (
                not 0 <= k < len(old)
                or not q["tail"]
                or old[k] == line[k]
                or games.ev.arena.result(b, key[1], line) != y
            ):
                raise ValueError("invalid continuation")
            prev = 0
            for ply, depth in changes:
                if (
                    not prev < ply <= len(line)
                    or line[ply - 1][0]
                    or depth not in (2, 3)
                ):
                    raise ValueError("invalid intervention")
                if not y and len(line) < ply + 2 * depth:
                    raise ValueError("lost within guarantee")
                prev = ply
                c["depth", depth] += 1
            c[key[2], y - r["score"]] += 1
    print(c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        games.write(a.output, a.workers, run, paired200.read(a.source))
    summary(a.source, a.output)
