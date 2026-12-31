"""Run the same decisions on both physical seats, sharing already played lines."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import process_time

import torch

from junqi.envs.game import private_setup
from junqi.search import rail_intent as intent
from scripts import rail_eval
from scripts import rail_report as report

pe = rail_eval.pe
arena = pe.arena


def describe(c):
    return {**rail_eval.describe(c), "readings": [asdict(x) for x in c.readings]}


def first(offers, mode):
    return next((t for t, c in offers.items() if c.accept(mode)), None)


def available(saved, offers):
    # Only reuse decisions that were actually executed, never a hindsight score.
    cache = {}
    if not saved:
        return cache
    if saved["offers"] != [rail_eval.describe(c) for c in offers.values()]:
        raise ValueError("different baseline alarms")
    for mode, branch in saved["trials"].items():
        t = branch["at"]
        if (
            not rail_eval.rail.Plan.accept(offers[t], mode)
            or tuple(branch["suffix"][0][1:3]) != offers[t].move
            or (t in cache and branch != cache[t])
        ):
            raise ValueError("different baseline defence")
        cache[t] = branch
    return cache


@torch.no_grad()
def compare(item):
    job, saved = item
    group, i, version, r = job
    actor = pe.controller(version).actor
    start = process_time()
    offers = pe.screen(
        actor, private_setup(r["board"], 0), r["first"], r["events"], strategy=intent
    )
    elapsed = process_time() - start
    cache = available(saved, offers)
    trials = {}
    replayed = []
    for mode in intent.MODES:
        t = first(offers, mode)
        if t is None:
            continue
        if t not in cache:
            _, c, follow, h, score = pe.play(version, r, mode, offers, strategy=intent)
            replayed.append(mode)
            if not c:
                continue
            t = len(c.root.history)
            cache[t] = {"at": t, "follow": follow, "suffix": h[t:], "score": score}
        trials[mode] = cache[t]
    return {
        "group": group,
        "game": i,
        "offers": [describe(c) for c in offers.values()],
        "trials": trials,
        "replayed": replayed,
        "seconds": elapsed,
    }


def jobs(runs, saved):
    if saved:
        yield from report.games(runs, saved)
    else:
        for job in pe.ev.jobs(pe.ev.datasets(runs)):
            yield job, None


def run(runs, output, workers, saved):
    arena.search.setup()
    work = list(jobs(runs, saved))
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for n, row in enumerate(pool.map(compare, work), 1):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if row["trials"] or n % 128 == 0:
                print(
                    n,
                    row["group"],
                    row["game"],
                    row["replayed"],
                    {k: a["at"] + 1 for k, a in row["trials"].items()},
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--saved", type=Path)
    run(**vars(p.parse_args()))
