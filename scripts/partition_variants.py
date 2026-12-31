"""Replay two diagnosed decisions with one matched army per possible rank."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from scripts import partition_check as ck
from scripts import partition_eval as pe
from scripts import partition_window as window
from scripts.route_variants import Resume, public

arena = pe.arena


def restore(version, own, first, h, seat):
    player = pe.Player(pe.controller(version), "belief")
    events = [list(reverse(e)) for e in h] if seat else h
    state = None
    for t in range(first, len(h), 2):
        m, state = player.step(
            own[::-1] if seat else own, seat, first ^ seat, events[:t], state
        )
        if player.change or tuple(events[t][1:3]) != m:
            raise ValueError("different defence before study")
    return state


@torch.no_grad()
def jobs(sources):
    for (g, i, t), path in zip(
        [("127", 24, 95), ("129", 45, 192)], sources, strict=True
    ):
        data, version = arena.rows(path, g)
        row = data[i - 1]
        first = row["first"]
        h = row["events"][:t]
        own = private_setup(row["board"], 0)
        v = reconstruct(own, 0, first, h)
        old = tuple(row["events"][t][1:3])
        c = pe.cover.propose(pe.controller(version).actor, v, old)
        if not c or not c.accept("belief"):
            raise ValueError("missing trigger")
        states = [restore(version, own, first, h, s) for s in (0, 1)]
        d = c.peak("belief")
        for rank in d.support:
            b = ck.draw(v, d, rank, 13200 + rank)
            yield g, i, version, first, b, states, c, rank


def branch(version, first, b, states, c, mode):
    h = public(c.root)
    pair = []
    for seat, state in enumerate(states):
        p = pe.controller(version)
        if mode == "window":
            p = window.Player(p)
        if mode == "belief":
            p = pe.Player(p, mode)
        line, score = arena.play(Resume(p, state, len(h)), b, first, seat, prefix=h)
        change = getattr(p, "change", None)
        if (
            line[: len(h)] != h
            or score != arena.result(b, first, line)
            or (tuple(line[len(h)][1:3]) != c.old if mode == "base" else change != c)
            or mode != "base"
            and score == 0
            and len(line) <= len(h) + 4
        ):
            raise ValueError("different proposal, prefix or score")
        pair.append((line[len(h) :], score, getattr(p, "adjustments", [])))
    if pair[0] != pair[1]:
        raise ValueError("different seats")
    suffix, score, adjustments = pair[0]
    return {"suffix": suffix, "score": score, "adjustments": adjustments}


@torch.no_grad()
def compare(job):
    g, i, version, first, b, states, c, rank = job
    results = {}
    for mode in ("base", "window", "belief"):
        if mode == "belief" and not results["window"]["adjustments"]:
            results[mode] = results["window"]
        else:
            results[mode] = branch(version, first, b, states, c, mode)
    return {
        "group": g,
        "game": i,
        "rank": rank,
        "threat": rank in c.peak("belief").ranks,
        "results": results,
    }


def run(sources, output, workers):
    arena.search.setup()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for result in pool.map(compare, jobs(sources)):
            print(json.dumps(result), file=f, flush=True)
            print(
                result["group"],
                result["rank"],
                {k: d["score"] for k, d in result["results"].items()},
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path, nargs=2)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
