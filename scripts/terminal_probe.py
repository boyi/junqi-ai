"""Post-hoc full-search controls for the exact same hypothetical armies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from scripts import terminal_eval as ev
from scripts.flag_probe_trial import play

arena = ev.arena


def restore(case, expected, seat):
    base, head = arena.controller(case.version)
    trial = arena.plan.Trial(base, "early", head)
    h = list(map(reverse, case.history)) if seat else case.history
    own = case.own[::-1] if seat else case.own
    first = case.first ^ seat
    state = None
    for t in range(case.first, len(h), 2):
        m, state = trial.step(own, seat, first, h[:t], state)
        if trial.offer or m != tuple(h[t][1:3]):
            raise ValueError("changed prefix")
    _, post = trial.step(own, seat, first, h, state)
    if trial.offer != expected or arena.plan.blocked(post, len(h)):
        raise ValueError("uncertified alternative")
    return trial, post


class Forced:
    """Start either branch with the verified private state, then play freely."""

    def __init__(self, version, ply, move, post):
        base, head = arena.controller(version)
        self.player = arena.plan.Trial(base, "early", head).fresh()
        self.actor = base.actor
        self.ply, self.move, self.post = ply, move, post

    def step(self, own, side, first, events, state):
        if len(events) == self.ply - 1:
            return rotate(self.move, side), self.post
        return self.player.step(own, side, first, events, state)


def schedule(case, offer):
    base, _ = arena.controller(case.version)
    v = reconstruct(case.own, 0, case.first, case.history)
    post = [restore(case, offer, seat)[1] for seat in (0, 1)]
    for j, seed in enumerate(ev.policy.SEEDS):
        boards = arena.plan.armies(
            base if case.version == "119" else base.base, v, seed=seed
        )
        if len(boards) != arena.plan.DRAWS:
            raise ValueError("incomplete army sample")
        for k, b in enumerate(boards):
            yield case, offer, post, j * arena.plan.DRAWS + k, b


@torch.no_grad()
def compare(job):
    case, offer, post, k, board = job
    scores, lines = [], []
    for m in (offer.old, offer.new):
        runs = []
        for side in (0, 1):
            p = Forced(case.version, offer.ply, m, post[side])
            runs.append(play(p, board, case.first, side, prefix=case.history))
        h, score = runs[0]
        if (
            runs[0] != runs[1]
            or tuple(h[offer.ply - 1][1:3]) != m
            or arena.result(board, case.first, h) != score
        ):
            raise ValueError("changed proposal, result, or rotated game")
        scores.append(score)
        lines.append(h[offer.ply - 1 :])
    return {
        "group": case.group,
        "game": case.game,
        "army": k,
        "scores": scores,
        "paths": lines,
    }


@torch.no_grad()
def run(output, runs, select, workers):
    arena.search.setup()
    groups = ev.datasets(runs)
    cases = {c.key: (c, o) for c, o in ev.cases(groups)}
    jobs = []
    for g, i in select:
        jobs.extend(schedule(*cases[g, int(i)]))
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for entry in pool.map(compare, jobs):
            print(json.dumps(entry, separators=(",", ":")), file=f, flush=True)
            print(
                entry["group"],
                entry["game"],
                entry["army"],
                entry["scores"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    ev.inputs(p)
    p.add_argument(
        "--case",
        dest="select",
        nargs=2,
        metavar=("GROUP", "GAME"),
        action="append",
        required=True,
    )
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
