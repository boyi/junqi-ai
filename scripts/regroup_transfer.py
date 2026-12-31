"""Compare fast and searched continuation scores on identical compatible armies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import regroup_search as search
from scripts import regroup_study as study
from scripts.assault_games import BASE
from scripts.flag_probe_trial import play


class Resume:
    """Rebuild each private plan from that seat's events at the first live turn."""

    def __init__(self, player, at):
        self.player = player
        self.actor = player.actor
        self.at = at

    def step(self, own, side, first, events, pending=None):
        if len(events) == self.at:
            for t in range(first ^ side, self.at, 2):
                m, pending = self.player.step(own, side, first, events[:t], pending)
                if m != tuple(events[t][1:3]):
                    raise ValueError("private plan failed to replay")
        return self.player.step(own, side, first, events, pending)


def setup():
    global actor
    search.setup()
    actor = load_actor(BASE)
    del actor.search


@torch.no_grad()
def compare(job):
    n, sample, v, prefix, board, case = job
    sims = []
    searched = []
    t = case["t"]
    for k, move in enumerate(case["moves"]):
        s = Simulation(board, v.history)
        if s.decision() != v:
            raise ValueError("private decision drift")
        s.move(tuple(move))
        sims.append(s)
        results = []
        for seat in (0, 1):
            player = search.reserve.player
            if k:
                player = search.Trial(player)
            line, score = play(
                Resume(player, t), board, prefix[0][0], seat, prefix=prefix
            )
            if line[t][1:3] != move:
                raise ValueError("different move across hidden armies")
            if k:
                (d,) = player.trace
                if (d["t"], d["staged"], d["x"]) != (t, case["staged"], case["x"]):
                    raise ValueError("decision changed")
            results.append((line, score))
        if results[0] != results[1]:
            raise ValueError("rotation mismatch")
        searched.append(results[0][1])
    return {"n": n, "sample": sample, "fast": finish(actor, sims), "searched": searched}


def run(original, changes, pairs, output, workers):
    study.arena.setup()
    rows = list(search.controls(original, changes))
    jobs = []
    with pairs.open() as f:
        for (n, *_), r in zip(study.STUDIES, map(json.loads, f), strict=True):
            entry = study.pack(rows[n - 1], r)
            v, prefix, group, _ = study.matched(entry, r["case"], 128)
            for sample, _, board in group[:8]:
                jobs.append((n, sample, v, prefix, board, r["case"]))
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup) as pool,
    ):
        for r in pool.map(compare, jobs):
            print(json.dumps(r), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("original", "changes", "pairs", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
