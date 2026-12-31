"""Paired regression: certify the intervention before comparing any outcomes."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import route_attack as route
from scripts import return_eval as arena
from scripts import route_check, terminal_finish

MODES = ("single", "loose", "route")


def datasets(runs):
    groups = {}
    seen = set()
    for g, source in runs:
        if g in groups or g not in (*arena.SCHEDULE, "126", "127", "128"):
            raise ValueError("invalid group")
        data, version = arena.rows(Path(source), g)
        ids = {
            arena.ev.identity(half)
            for r in data
            for half in arena.ev.games.halves(r["board"])
        }
        if ids & seen:
            raise ValueError("cross-batch layout overlap")
        seen.update(ids)
        groups[g] = (version, data)
    return groups


def screen(own, first, h):
    """On a matching prefix, compare the actual two private views at every step."""
    mem = Memory(own, 0, first)
    back = Memory(own[::-1], 1, first ^ 1)
    plans = {}
    info = {}
    for t, e in enumerate(h):
        if e[0] == 0:
            v = mem.decision()
            if v != back.decision():
                raise ValueError("different private history after rotation")
            old = tuple(e[1:3])
            if old not in v.actions:
                raise ValueError("illegal baseline")
            for mode in ("loose", "route"):
                if mode in plans:
                    if "at" not in info[mode] and plans[mode].move(v) != old:
                        info[mode]["at"] = t
                    continue
                start = perf_counter()
                plan = route.start(v, old, precise=mode == "route")
                elapsed = perf_counter() - start
                if plan is None:
                    continue
                choices = route_check.verify(plan, precise=mode == "route")
                plans[mode] = plan
                info[mode] = {
                    "start": t,
                    "depth": plan.depth,
                    "seconds": elapsed,
                    "dual": all(route.masks(v)[i] & (1 << 12) for i in (1, 3)),
                    "audit": choices,
                }
                if plan.move(v) != old:
                    info[mode]["at"] = t
        mem.push(e)
        back.push(reverse(e))
    return plans, info


def live(version, r, plan, mode, at):
    lines = []
    for seat in (0, 1):
        base, head = arena.controller(version)
        trial = route.Player(
            arena.plan.Trial(base, "early", head).fresh(), precise=mode == "route"
        )
        h, score = arena.play(trial, r["board"], r["first"], seat)
        if (
            trial.proof != plan
            or h[:at] != r["events"][:at]
            or h[at][1:3] == r["events"][at][1:3]
            or len(h) > len(plan.root.history) + 2 * plan.depth - 1
            or score != 1
            or arena.result(r["board"], r["first"], h) != score
        ):
            raise ValueError("live game did not realize the certificate")
        lines.append(h)
    if lines[0] != lines[1]:
        raise ValueError("rotation changed the live line")
    return lines[0]


@torch.no_grad()
def compare(job):
    g, i, version, r = job
    own = private_setup(r["board"], 0)
    h = r["events"]
    plans, info = screen(own, r["first"], h)
    for mode, plan in plans.items():
        d = info[mode]
        if "at" in d:
            line = live(version, r, plan, mode, d["at"])
            d["suffix"] = line[d["at"] :]
        elif r["score"] != 1 or len(h) > d["start"] + 2 * plan.depth - 1:
            raise ValueError("unconverted matching line")
    change = terminal_finish.screen(own, r["first"], h)
    if change is not None:
        line = terminal_finish.verify(r, version, change)
        t = change[0]
        info["single"] = {"start": t, "at": t, "suffix": line[t:]}
    return {"group": g, "game": i, "tests": info}


def jobs(groups):
    for g, (version, data) in groups.items():
        for i, r in enumerate(data, 1):
            yield g, i, version, r


@torch.no_grad()
def run(output, runs, workers):
    arena.search.setup()
    groups = datasets(runs)
    counts = Counter()
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for n, (job, result) in enumerate(
            zip(jobs(groups), pool.map(compare, jobs(groups)), strict=True), 1
        ):
            g, i, _version, r = job
            for mode, x in result["tests"].items():
                counts[mode] += 1
                if "at" in x:
                    counts[mode + "_changed"] += 1
                    print(g, i, mode, x["at"] + 1, r["score"], "to 1", flush=True)
            print(json.dumps(result, separators=(",", ":")), file=out, flush=True)
            if n % 32 == 0:
                print(n, counts, flush=True)
    print("done", n, counts)


def inputs(p):
    p.add_argument(
        "--run",
        dest="runs",
        action="append",
        nargs=2,
        required=True,
        metavar=("GROUP", "FILE"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    inputs(p)
    run(**vars(p.parse_args()))
