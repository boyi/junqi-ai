"""Retrospective only. Count repeat exposures, including after the first rescue."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from scripts import partition_gate as gate

report = gate.report
pe = report.pe
cover = pe.cover


def decisions(actor, own, first, h):
    """No enemy ranks in the candidate or in the choice of a defending move."""
    mem = Memory(own, 0, first)
    for e in h:
        if e[0] == 0:
            v = mem.decision()
            old = tuple(e[1:3])
            d = cover.Defence(v)
            if not d.check([old], 2, True):
                held = d.check(v.actions, 2, True)
                if held and (bad := cover.threats(d, old, 2)):
                    risks, forced = cover.partition(d, actor, bad)
                    yield cover.Cover(v, old, min(held), risks, forced, False)
        mem.push(e)


def count(actor, r, h):
    own = private_setup(r["board"], 0)
    score = report.score(r, h)
    candidates = list(decisions(actor, own, r["first"], h))
    c = Counter(threats=len(candidates))
    for q in candidates:
        kind = report.realized(q, r["board"])
        if kind == "unconfirmed":
            continue
        report.ck.guard(q.root, q.move)
        c["confirmed"] += 1
        c[kind] += 1
        c["single"] += gate.single(q.root)
        if not q.accept("belief"):
            c["below_threshold"] += 1
        elif cover.propose(actor, q.root, q.old) is None:
            c["failed_screen"] += 1
        else:
            c["passes_local_checks"] += 1
        c["short"] += score == 0 and len(h) <= len(q.root.history) + 4
    c["games"] = int(c["confirmed"] > 0)
    c["short_games"] = int(c["short"] > 0)
    return c


@torch.no_grad()
def compare(job):
    (g, i, version, r), d, w = job
    if any((z["group"], z["game"]) != (g, i) for z in (d, w)):
        raise ValueError("different game")
    actor = pe.controller(version).actor
    h = r["events"]
    original = count(actor, r, h)
    stats = {"base": original}
    t = d["trials"].get("belief", {}).get("at")
    if t != w.get("at"):
        raise ValueError("inconsistent start")
    if t is not None:
        v = gate.reconstruct(private_setup(r["board"], 0), 0, r["first"], h[:t])
        after = report.path(r, w)
        if after[t][1:3] == h[t][1:3] or report.score(r, after) != w["score"]:
            raise ValueError("wrong intervention")
        stats["window"] = count(actor, r, after)
        if not gate.single(v):
            stats["gate"] = stats["window"]
    return "fresh" if g == "132" else version, stats


def run(runs, primary, extended, output, workers):
    pe.arena.search.setup()
    data = defaultdict(lambda: {m: Counter() for m in ("base", "window", "gate")})
    work = list(report.games(runs, primary, extended))
    with ProcessPoolExecutor(workers, initializer=pe.arena.search.setup) as pool:
        for n, (name, counts) in enumerate(pool.map(compare, work, chunksize=4), 1):
            for mode, total in data[name].items():
                total.update(counts.get(mode, counts["base"]))
            if n % 128 == 0:
                print(n, flush=True)
    with output.open("x") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    for name in ("primary", "extended", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
