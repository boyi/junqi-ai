"""Offline check of identity weights. Score one condition per game before gating."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from scripts import partition_eval as pe

cover = pe.cover


def scan(actor, own, first, h):
    """Take the earliest conditional exposure and lowest square, independent of weight."""
    mem = Memory(own, 0, first)
    c = Counter()
    first_risk = None
    for event in h:
        if not event[0]:
            v = mem.decision()
            m = tuple(event[1:3])
            d = cover.Defence(v)
            if not d.check([m], 2, True) and d.check(v.actions, 2, True):
                c["uncertain"] += 1
                bad = cover.threats(d, m, 2)
                if bad:
                    c["conditional"] += 1
                    if first_risk is None:
                        risks, _ = cover.partition(d, actor, bad)
                        r = risks[0]
                        first_risk = cover.Evidence(v.history).at[r.cell], r
        mem.push(event)
    return c, first_risk


def compare(job):
    (g, _, version, r) = job
    actor = pe.arena.controller(version)[0].actor
    c, query = scan(actor, private_setup(r["board"], 0), r["first"], r["events"])
    # The label is used by the referee after predictions have been recorded.
    if query:
        token, d = query
        actual = -r["board"][token]
        if actual not in d.support:
            raise ValueError("incompatible army")
        y = int(actual in d.ranks)
        c["games"] += 1
        c["hits"] += y
        c["engineer_only"] += d.ranks == (1,)
        for method, p in (
            ("equal", len(d.ranks) / len(d.support)),
            ("belief", d.weight),
        ):
            c[method + "_brier"] += (y - p) ** 2
            c[method + "_weight"] += p
            if p >= 0.25:
                c[method + "_positive"] += 1
                c[method + "_correct"] += y
    return "fresh" if g == "132" else "history", c


def run(runs, output, workers):
    pe.arena.search.setup()
    work = list(pe.ev.jobs(pe.ev.datasets(runs)))
    stats = defaultdict(Counter)
    with ProcessPoolExecutor(workers, initializer=pe.arena.search.setup) as pool:
        for n, (key, c) in enumerate(pool.map(compare, work, chunksize=8), 1):
            stats[key].update(c)
            if n % 256 == 0:
                print(n, flush=True)
    for k, c in stats.items():
        for m in ("equal", "belief"):
            for label in ("brier", "weight"):
                if c["games"]:
                    c[m + "_" + label] /= c["games"]
        print(k, c)
    with output.open("x") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
