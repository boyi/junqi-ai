"""Play the primary paired decision from the opening in both physical seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.paired_reserve import Gate
from junqi.search import outlast
from scripts import outlast_eval as trial

ev = trial.ev


@torch.no_grad()
def verify(job):
    g, p = job
    if any(g[k] != p[k] for k in ("game", "group")) or p["base"] != g["score"]:
        raise ValueError("mismatched game")
    record = {"group": p["group"], "game": p["game"]}
    if "at" not in p:
        return record
    gate = Gate(ev.web.player.base.nets)
    t = p["at"]
    b, first, control = g["board"], g["first"], g["events"]
    out = []
    for seat in (0, 1):
        trace = trial.Trace()
        trace.player = outlast.Player(ev.web.player, gate, extend=True)
        h, y = ev.arena.play(trace, b, first, seat)
        if (
            ev.arena.result(b, first, h) != y
            or h[:t] != control[:t]
            or not trace.plan
            or trace.plan[0][0] != t
        ):
            raise ValueError("wrong decision point")
        out.append((h, y, trace.plan))
    if out[0] != out[1]:
        raise ValueError("seat affected gated trajectory")
    h, y, plan = out[0]
    changed = h != control
    if changed:
        if h[t] != p["suffix"][0]:
            raise ValueError("different intervention")
        alt = outlast.Player(ev.web.player, extend=True)
        if ev.arena.play(alt, b, first, 0, prefix=control[:t]) != (h, y):
            raise ValueError("replay diverged after accepting the plan")
    elif len(plan) != 1 or y != g["score"]:
        raise ValueError("rejected plan did not release control")
    record.update(at=t, changed=changed, score=y)
    return record


def run(source, pairs, output, workers):
    with (
        source.open() as a,
        pairs.open() as b,
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        jobs = zip(map(json.loads, a), map(json.loads, b), strict=True)
        count = used = 0
        for r in pool.map(verify, jobs):
            count += int("at" in r)
            used += int(r.get("changed", False))
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
    if not count:
        raise ValueError("no evaluated decisions")
    print("replayed, changed", count, used)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "pairs", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
