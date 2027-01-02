"""Matched searched games for four ways of avoiding quiet returns."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, rotate
from scripts import continuation_eval as ev
from scripts import fit_continuation as fit
from scripts import regroup_search as search
from scripts import replan_eval
from scripts import return_plan as plan
from scripts import worlds128_eval as previous
from scripts.flag_probe_trial import play

SCHEDULE = {
    "121": (4500121, 24),
    "122": (4501122, 24),
    "123": (4503123, 16),
    "extra": (4504123, 8),
    "129": (4501129, 48),
    "130": (4501130, 40),
    "131": (4501131, 40),
    "132": (4501132, 40),
    "134": (4501134, 32),
    "134b": (4502134, 24),
    "135": (4501135, 32),
    "136": (4501136, 48),
    "137": (4501137, 32),
    "138": (4501138, 32),
    "138b": (4502138, 16),
    "139": (4501139, 32),
    "139b": (4502139, 16),
    "140": (4501140, 32),
    "140b": (4502140, 16),
    "141": (4501141, 32),
    "141b": (4502141, 16),
    "142": (4501142, 32),
    "143": (4501143, 32),
    "143b": (4502143, 16),
    "144": (4501144, 32),
    "144b": (4502144, 16),
    "145": (4501145, 32),
    "147": (4501147, 16),
    "148": (4501148, 32),
    "149": (4501149, 32),
    "149b": (4502149, 16),
    "150": (4501150, 48),
    "151": (4501151, 32),
    "151b": (4502151, 16),
    "151c": (5502151, 16),
    "152": (4501152, 32),
    "153": (4501153, 32),
    "153b": (4502153, 16),
    "154": (4501154, 16),
    "155": (4501155, 32),
    "155b": (4502155, 16),
    "156": (4501156, 32),
    "158": (4501158, 32),
    "159": (4501159, 32),
    "160": (4501160, 32),
    "161": (4501161, 32),
    "162": (4501162, 32),
    "163": (4501163, 32),
    "163b": (4502163, 32),
    "164": (4501164, 64),
    "165": (4501165, 64),
    "166": (4501166, 64),
    "167": (4501167, 64),
    "167b": (4502167, 64),
    "168": (4501168, 64),
    "169": (4501169, 64),
    "170": (4501170, 64),
    "171": (4501171, 64),
    "172": (4501172, 64),
    "173": (4501173, 64),
    "175": (4501175, 64),
    "176": (4501176, 128),
    "177": (4501177, 128),
    "178": (4501178, 64),
    "179": (4501179, 48),
    "180": (4501180, 32),
    "181": (4501181, 32),
    "182": (4501182, 48),
    "184": (4501184, 32),
    "184b": (4502184, 24),
}


def result(board, first, events):
    game = fit.replay(board, first, events)
    if not game.is_terminal():
        raise ValueError("nonterminal trajectory")
    return (game.get_rewards()[0] + 1) / 2


def screen(own, first, events):
    """Superset of possible first changes. The controller never sees this set."""
    mem = Memory(own, 0, first)
    possible = {False: [], True: []}
    for t, e in enumerate(events):
        if e[0] == 0 and mem.quiet >= 4:
            v = mem.decision()
            if plan.independent(v, tuple(e[1:3])):
                possible[plan.closing(v)].append(t + 1)
        mem.push(e)
    return possible


class Branch(plan.Trial):
    """Play each available alternative once. The earlier forecast can also decline it."""

    def __init__(self, base, late, head):
        super().__init__(base, "late" if late else "intent", head)
        self.elapsed = None

    def step(self, own, side, first, events, state=None):
        start = perf_counter()
        move, next_state = super().step(own, side, first, events, state)
        if self.offer and self.offer.ply == len(events) + 1:
            self.elapsed = perf_counter() - start
            move = rotate(self.offer.new, side)
        return move, next_state


@lru_cache(None)
def heads():
    return previous.readers()


def controller(version):
    if version == "119":
        return search.reserve.player.base, None
    if version != "128":
        raise ValueError("unknown base")
    return search.reserve.player, heads()["128"]


def verify(r, possible, line, score, offer):
    h = r["events"]
    if offer is None:
        if (line, score) != (h, r["score"]):
            raise ValueError("control changed")
        return
    k = offer.ply - 1
    if (
        offer.ply not in possible
        or line[:k] != h[:k]
        or tuple(h[k][1:3]) != offer.old
        or tuple(line[k][1:3]) != offer.new
        or score != result(r["board"], r["first"], line)
    ):
        raise ValueError("unexpected branch")


@torch.no_grad()
def compare(job):
    index, r, version, possible = job
    base, head = controller(version)
    branches = {}
    for late, turns in possible.items():
        if not turns:
            continue
        runs = []
        timings = []
        for seat in (0, 1):
            trial = Branch(base, late, head)
            line, score = play(trial, r["board"], r["first"], seat)
            verify(r, turns, line, score, trial.offer)
            runs.append((line, score, trial.offer))
            timings.append(trial.elapsed)
        if runs[0] != runs[1]:
            raise ValueError("rotating changed the move, forecast, or game")
        if trial.offer:
            if trial.offer.late != late:
                raise ValueError("wrong phase")
            branches["late" if late else "early"] = {
                "offer": asdict(trial.offer),
                "events": line,
                "score": score,
                "seconds": timings,
            }
    return index, branches


def rows(source, group):
    data = list(map(json.loads, source.read_text().splitlines()))
    if group in SCHEDULE:
        jobs = ev.fresh.schedule(ev.POOLS, *SCHEDULE[group])
        ev.validate(data, jobs)
        version = "119"
    else:
        previous.schedule(data, int(group))
        version = "128"
    for r in data:
        if version == "128":
            pair = previous.checked(r, search.reserve.player.actor)
            if previous.select(heads(), pair)["128"]:
                r["events"], r["score"] = r["line"], r["after"]
        if result(r["board"], r["first"], r["events"]) != r["score"]:
            raise ValueError("wrong control score")
    return data, version


def jobs(data, version):
    for i, r in enumerate(data, 1):
        possible = screen(private_setup(r["board"], 0), r["first"], r["events"])
        if any(possible.values()):
            yield i, r, version, possible


def select(branches, mode):
    label = "late" if mode == "late" else "early"
    if label in branches and plan.Offer(**branches[label]["offer"]).accept(mode):
        return label
    return "base"


def cycles(events):
    return sum(
        all(not e[3] for e in events[t - 6 : t + 1])
        and events[t][0] == 0
        and events[t - 6][1:3] == events[t - 2][1:3][::-1]
        and events[t - 4][1:3] == events[t][1:3][::-1]
        and len(set(tuple(events[t - 6][1:3]) + tuple(events[t - 4][1:3]))) == 4
        for t in range(6, len(events))
    )


def report(data, results):
    baseline = [r["score"] for r in data]
    for mode in ("base", *plan.MODES):
        scores = []
        turns = changes = 0
        for i, r in enumerate(data, 1):
            branches = results.get(i, {})
            label = "base" if mode == "base" else select(branches, mode)
            row = r if label == "base" else branches[label]
            changes += label != "base"
            scores.append(row["score"])
            turns += cycles(row["events"])
        print(
            mode,
            changes,
            turns,
            [scores.count(p) for p in (1, 0.5, 0)],
            sum(scores),
            replan_eval.summary(scores, baseline, 4),
            flush=True,
        )
    times = [t for d in results.values() if "early" in d for t in d["early"]["seconds"]]
    if times:
        print("decision seconds, median/p95/max", np.quantile(times, [0.5, 0.95, 1]))


@torch.no_grad()
def run(source, group, output, workers):
    search.setup()
    data, version = rows(source, group)
    work = list(jobs(data, version))
    print("potential games", len(work), flush=True)
    results = {}
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=search.setup) as pool,
    ):
        for i, d in pool.map(compare, work):
            results[i] = d
            print(
                json.dumps({"game": i, "branches": d}, separators=(",", ":")),
                file=f,
                flush=True,
            )
            print(
                i,
                data[i - 1]["score"],
                [
                    (
                        v["offer"]["ply"],
                        v["offer"]["counts"],
                        v["offer"]["clears"],
                        v["score"],
                    )
                    for v in d.values()
                ],
                flush=True,
            )
    report(data, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("group", choices=(*SCHEDULE, "126", "127", "128"))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
