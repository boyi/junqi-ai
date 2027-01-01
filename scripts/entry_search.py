"""Paired 140 controls and actual searched continuations for earlier attacks."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.envs.game import private_setup, rotate
from junqi.search import entry_play as play
from scripts import active_eval as ev
from scripts import entry_pairs as pairs


class Trace:
    def __init__(self, accept):
        self.agent = play.Player(ev.web.player, accept)
        self.actor = self.agent.actor
        self.seen = []

    def step(self, own, seat, first, h, state):
        a, post = self.agent.step(own, seat, first, h, state)
        if post.considered and (not state or not state.considered):
            self.seen.append((len(h), rotate(a, seat)))
        return a, post


def play_both(b, first, accept=None):
    records = []
    for seat in (0, 1):
        agent = Trace(accept)
        h, y = ev.arena.play(agent, b, first, seat)
        if y != ev.arena.result(b, first, h):
            raise ValueError("incorrect result")
        records.append((h, y, agent.seen))
    if records[0] != records[1]:
        raise ValueError("different decision or trajectory across seats")
    return records[0]


@torch.no_grad()
def compare(job):
    group, i, r, row = job
    h, base = ev.baseline(r, row)
    b, first = r["board"], r["first"]
    rec = {"group": group, "game": i, "base": base, "score": base}
    own = private_setup(b, 0)
    hit = next(pairs.scan(ev.web.player.actor, own, first, h, True), None)
    if not hit:
        return rec
    t, v, c = hit
    if not play.safe(v, c):
        rec["veto"] = "tactics"
        return rec
    line, y, seen = play_both(b, first)
    if line[:t] != h[:t] or seen != [(t, tuple(line[t][1:3]))]:
        raise ValueError("screen missed an earlier change")
    if line == h:
        if y != base:
            raise ValueError("inconsistent score")
        rec["veto"] = "pending"
        return rec
    if tuple(line[t][1:3]) != c.attack or tuple(h[t][1:3]) != c.wait:
        raise ValueError("incorrect fork")
    rec.update(
        at=t,
        offer=asdict(c),
        x=play.entry.features(ev.web.player.actor, v, c),
        wait=pairs.labels(h[t:], base),
        direct=pairs.labels(line[t:], y),
        suffix=line[t:],
        control=h[t:],
        score=y,
    )
    return rec


def run(output, archive, runs, workers):
    before, after, counts = [], [], Counter()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for rec in pool.map(compare, ev.data.jobs(archive, runs)):
            print(json.dumps(rec, separators=(",", ":")), file=f, flush=True)
            before.append(rec["base"])
            after.append(rec["score"])
            if "at" in rec:
                counts["changed"] += 1
                print(
                    rec["group"],
                    rec["game"],
                    rec["at"] + 1,
                    rec["offer"]["wait"],
                    rec["offer"]["attack"],
                    before[-1],
                    after[-1],
                    flush=True,
                )
            elif "veto" in rec:
                counts[rec["veto"]] += 1
    print(len(before), dict(counts), Counter(before), Counter(after))
    print(ev.web.stats.report.summary(after, before, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--archive", nargs=3, action="append", default=[])
    p.add_argument("--runs", nargs=2, action="append", default=[])
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
