"""Run both searched players to termination on the same twelve draws, in both seats."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.search import outlast
from junqi.search import paired_reserve as sim
from scripts import paired_reserve_draws as audit

ev = audit.ev
CASES = (("149", 23), ("149", 81), ("149b", 45))


@torch.no_grad()
def jobs(source, pairs):
    found = []
    base = ev.web.player
    for key, own, f, h, old in audit.forks(source, pairs):
        if key not in CASES:
            continue
        found.append(key)
        v = reconstruct(own, 0, f, h)
        q = outlast.propose(base.actor, v, old)
        if q is None:
            raise ValueError("missing decision")
        for i, b in enumerate(sim.sample(base.actor, base.base.nets, v)):
            yield key, i, b, f, h, q
    if tuple(found) != CASES:
        raise ValueError("missing reference games")


@torch.no_grad()
def play(job):
    (g, n), i, b, f, h, q = job
    r = {"group": g, "game": n, "sample": i, "at": len(h)}
    base = ev.web.player
    for k, player, m in (
        ("old", base, q.old),
        ("new", outlast.Player(base, extend=True), q.move),
    ):
        args = (player, b, f)
        line, y = ev.arena.play(*args, 0, prefix=h)
        if (
            line[: len(h)] != h
            or line[len(h)][1:3] != list(m)
            or ev.arena.play(*args, 1, prefix=h) != (line, y)
            or ev.arena.result(b, f, line) != y
        ):
            raise ValueError("seat or decision mismatch")
        r[k] = {"line": line[len(h) :], "score": y}
    return r


def run(source, pairs, output, workers):
    ev.web.setup()
    scores = {case: Counter() for case in CASES}
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for r in pool.map(play, jobs(source, pairs)):
            scores[r["group"], r["game"]][r["old"]["score"], r["new"]["score"]] += 1
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            if r["sample"] + 1 == sim.COUNT:
                print(r["group"], r["game"], scores[r["group"], r["game"]], flush=True)
    if any(sum(c.values()) != sim.COUNT for c in scores.values()):
        raise ValueError("incomplete paired study")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "pairs", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
