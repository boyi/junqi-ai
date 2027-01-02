"""Decide on masked post-probe views, before playing any scored branches."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import second_runner as policy
from junqi.search.advance140 import State
from scripts import save_trial
from scripts.branch_audit import unchanged
from scripts.flag_location_rows import games


def roots(path):
    with path.open() as src:
        for r in map(json.loads, src):
            if r.get("idle"):
                yield r


def screen(r):
    b, h, f = r["board"], r["prefix"], r["key"][3]
    v = reconstruct(private_setup(b, 0), 0, f, h)
    old = tuple(r["old"])
    actor = games.ev.web.player.actor
    result = {name: r[name] for name in ("key", "flip", "old")}
    start = perf_counter()
    route = policy.proposal(actor, v, old)
    if route is None:
        return result
    pairs = policy.evaluate(actor, v, old, route)
    result.update(**asdict(route), pairs=pairs, seconds=perf_counter() - start)
    for army in (b, *draws(v, 1, 18902)):
        for args in unchanged(v, army, f, h):
            action, post = save_trial.incumbent().step(*args, None)
            u = reconstruct(*args)
            if rotate(action, args[1]) != old or post != State():
                raise ValueError("changed baseline")
            probe = policy.proposal(actor, u, old)
            if probe != route or policy.evaluate(actor, u, old, probe) != pairs:
                raise ValueError("changed masked decision")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, screen, roots(a.cases))
