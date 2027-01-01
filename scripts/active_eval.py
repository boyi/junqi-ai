"""Paired trials of a two-mover defence on frozen 140 controls."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import active
from scripts import advance_losses as data

web = data.web
arena = web.ev.arena
observe = web.stats.report.observe


def baseline(r, row):
    if row is not None:
        if "early" not in row:
            raise ValueError("expected early records")
        item = web.stats.earlier(r, row, "early")
        return web.stats.report.line(r, item), item["score"] if item else r["score"]
    if web.ev.scan(web.player.actor, r) is None:
        return r["events"], r["score"]
    args = web.player, r["board"], r["first"]
    h, y = arena.play(*args, 0)
    if (h, y) != arena.play(*args, 1) or arena.result(r["board"], r["first"], h) != y:
        raise ValueError("invalid 140 record")
    return h, y


def scan(own, first, h):
    # Ignore outstanding plans, so pending commitments can only add reruns.
    a = Memory(own, 0, first)
    b = Memory(own[::-1], 1, first ^ 1)
    for t, e in enumerate(h):
        if e[0] == 0 and not e[3] and a.quiet < 65:
            v = a.decision()
            if v != b.decision():
                raise ValueError("different observations")
            if active.propose(web.player.actor, v, tuple(e[1:3])):
                return t
        a.push(e)
        b.push(reverse(e))
    return None


class Trace:
    def __init__(self):
        self.player = active.Player(web.player)
        self.actor = self.player.actor
        self.changes = []
        self.ms = []

    def step(self, own, seat, first, h, state):
        t = perf_counter()
        m, post = self.player.step(own, seat, first, h, state)
        self.ms.append((perf_counter() - t) * 1000)
        if post.used and (not state or not state.used or state.plan):
            self.changes.append((len(h), rotate(m, seat)))
        return m, post


def fork(b, first):
    traces = []
    timings = []
    for seat in (0, 1):
        p = Trace()
        h, y = arena.play(p, b, first, seat)
        if arena.result(b, first, h) != y:
            raise ValueError("score mismatch")
        traces.append((h, y, p.changes))
        timings.extend(p.ms)
    if traces[0] != traces[1]:
        raise ValueError("different moves or plans after rotation")
    return *traces[0], timings


def mobility(own, first, h, t):
    return [
        len({i for i, _ in observe(own, first, h[:k]).actions})
        for k in (t + 2, t + 4)
        if k < len(h)
    ]


@torch.no_grad()
def compare(job):
    g, i, r, row = job
    b, first = r["board"], r["first"]
    own = private_setup(b, 0)
    h, base = baseline(r, row)
    record = {"group": g, "game": i, "base": base, "score": base}
    start = scan(own, first, h)
    if start is None:
        return record, []
    line, y, nodes, times = fork(b, first)
    record["screen"] = start
    if not nodes:
        if (line, y) != (h, base):
            raise ValueError("unexplained difference")
        return record, times
    t, m = nodes[0]
    if (
        t < start
        or line[:t] != h[:t]
        or h[t][0]
        or m == tuple(h[t][1:3])
        or nodes
        != [(k, tuple(line[k][1:3])) for k in range(t, min(t + 6, len(line)), 2)]
    ):
        raise ValueError("incorrect change or follow-through")
    v = observe(own, first, h[:t])
    old = tuple(h[t][1:3])
    change = active.propose(web.player.actor, v, old)
    if not change or change.move != m:
        raise ValueError("cannot reproduce intervention")
    before = mobility(own, first, h, t)
    after = mobility(own, first, line, t)
    if any(n < 2 for n in after) or (not y and len(line) <= t + 6):
        raise ValueError("failed mobility or flag commitment")
    record.update(
        at=t,
        old=old,
        move=m,
        targets=change.targets,
        before=before,
        after=after,
        suffix=line[t:],
        score=y,
    )
    return record, times


def run(output, archive, runs, workers):
    times = []
    base = []
    after = []
    counts = Counter()
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=web.setup) as pool,
    ):
        for rec, ms in pool.map(compare, data.jobs(archive, runs)):
            print(json.dumps(rec, separators=(",", ":")), file=out, flush=True)
            base.append(rec["base"])
            after.append(rec["score"])
            times.extend(ms)
            counts["rerun"] += int("screen" in rec)
            if "at" in rec:
                counts["changed"] += 1
                for k in ("before", "after"):
                    counts[k] += int(any(n < 2 for n in rec[k]))
                print(
                    *[rec[k] for k in ("group", "game", "base", "score")],
                    rec["at"] + 1,
                    rec["old"],
                    rec["move"],
                    rec["before"],
                    rec["after"],
                    flush=True,
                )
    print(len(base), dict(counts), Counter(base), Counter(after))
    print(web.stats.report.summary(after, base, 4))
    if times:
        print(len(times), "decisions ms", np.quantile(times, [0.5, 0.95, 1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--archive", nargs=3, action="append", default=[])
    p.add_argument("--runs", nargs=2, action="append", default=[])
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
