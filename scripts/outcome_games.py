"""Unscreened full games. The control proposes the first fork, then declines it."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from junqi.search import outlast
from scripts import active_eval as ev
from scripts import paired_reserve_report as report

GROUPS = {
    "train": report.GROUPS["train"],
    "history": report.GROUPS["history"] + ("150",),
    "fresh": ("151",),
}


def layouts():
    parts = []
    for names in GROUPS.values():
        armies = {
            a
            for *_, b, _ in report.prev.schedule(names)
            for a in report.prev.check.layout(b)
        }
        if len(armies) != 3 * sum(report.prev.SCHEDULE[g][1] for g in names):
            raise ValueError("repeated layout")
        parts.append(armies)
    report.prev.check.separate(*parts)
    return list(map(len, parts))


def play(b, first, gate):
    results = []
    for seat in (0, 1):
        agent = outlast.Player(ev.web.player, gate, extend=True)
        h, y = ev.arena.play(agent, b, first, seat)
        if ev.arena.result(b, first, h) != y:
            raise ValueError("bad terminal label")
        results.append((h, y))
    if results[0] != results[1]:
        raise ValueError("different seats")
    return results[0]


@torch.no_grad()
def match(job):
    group, n, b, first = job
    seen = []

    def decline(actor, v, q):
        seen.append((len(v.history), q))
        return False

    h, y = play(b, first, decline)
    g = {"group": group, "game": n, "board": b, "first": first, "events": h, "score": y}
    r = {"group": group, "game": n, "base": y}
    if not seen:
        return g, r
    if len(seen) != 2 or seen[0] != seen[1]:
        raise ValueError("inconsistent proposal")
    t, q = seen[0]
    line, z = play(b, first, None)
    if h[:t] != line[:t] or h[t][1:3] != list(q.old) or line[t][1:3] != list(q.move):
        raise ValueError("different fork")
    count = ev.mobility(private_setup(b, 0), first, line, t)
    if any(x < 2 for x in count) or (len(line) <= t + 4 and z == 0):
        raise ValueError("failed commitment")
    r.update(at=t, offer=asdict(q), score=z, suffix=line[t:])
    return g, r


def run(source, labels, workers):
    print("layouts", layouts(), flush=True)
    with (
        source.open("x") as a,
        labels.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for i, (g, r) in enumerate(
            pool.map(match, report.prev.schedule(GROUPS["fresh"])), 1
        ):
            for f, obj in ((a, g), (out, r)):
                print(json.dumps(obj, separators=(",", ":")), file=f, flush=True)
            if not i % 16:
                print(i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
