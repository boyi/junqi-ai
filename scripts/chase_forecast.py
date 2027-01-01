"""Forecast all eligible prevention proposals on frozen games before reading replies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import Memory, private_setup
from junqi.models import aftermath
from junqi.search import attack_cost, pursuit_trap
from junqi.search import chase_intent as intent
from scripts import cost_chases
from scripts import reexposure_games as games
from scripts.reexposure_audit import audit, positions


def predict(base, nets, v, move, *, fit=False):
    offer = {}

    def observe(v, g, m, ranked):
        forcing = pursuit_trap.traps(g, m)
        selected = attack_cost.select(v, g, m, ranked)
        offer.update(
            forcing=forcing,
            active=bool(selected),
            optional=intent.can_wait(v, m, selected),
            recent=any(x == v.history[-1][2] for x, _ in forcing),
            votes=intent.votes(base, v, m, forcing),
        )
        if fit:
            offer["matches"] = intent.agreements(base, v)
            offer["majority"] = intent.agreements(
                base, v, quorum=2, stop=intent.REQUIRED
            )
        if nets:
            offer["learned"] = intent.probability(base.actor, nets, v, m, forcing)
        return ranked[0]

    pursuit_trap.prevent(base.actor, v, move, select=observe)
    return offer


@torch.no_grad()
def scan(base, nets, own, f, h, *, fit=False):
    """At each recorded move consider an offer even if the player had a pending plan."""
    mem = Memory(own, 0, f)
    for t, e in enumerate(h):
        if not e[0] and not e[3] and t + 1 < len(h):
            info = predict(base, nets, mem.decision(), tuple(e[1:3]), fit=fit)
            if info:
                yield t, info
        mem.push(e)


def grade(item, base, nets, *, fit=False):
    b, f, h = item
    rows = list(scan(base, nets, private_setup(b, 0), f, h, fit=fit))
    hits = {t for t, _, _, hit in audit(b, f, h) if hit}
    for t, r in rows:
        forcing = r.pop("forcing")
        played = cost_chases.chosen(h, t, forcing)
        r.update(
            ply=t,
            count=len(forcing),
            played=played,
            delayed=not played and cost_chases.delayed(h, t, forcing),
            combat=bool(h[t + 1][3]),
            taken_next=t + 2 in hits,
        )
    return [r for _, r in rows]


def stats(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    result = {"n": n}
    for name in ("played", "delayed", "combat", "taken_next"):
        result[name] = sum(r[name] for r in rows)
    for name, scores in (
        ("zero", [0.0] * n),
        ("sample", [r["votes"] / intent.DRAWS for r in rows]),
        ("learned", [r["learned"] for r in rows if "learned" in r]),
    ):
        if scores:
            result[name] = (
                round(fsum(scores), 3),
                round(
                    fsum(
                        (x - r["played"]) ** 2
                        for x, r in zip(scores, rows, strict=True)
                    )
                    / n,
                    5,
                ),
            )
    return result


def report(data):
    rows = [r for line in data for r in line]
    print("roles", len(data), "with offer", sum(bool(h) for h in data))
    for label, group in (
        ("all", rows),
        ("first", [h[0] for h in data if h]),
        ("164", [r for r in rows if r["active"]]),
        ("optional", [r for r in rows if r["optional"]]),
        ("recent", [r for r in rows if r["recent"]]),
        ("earlier", [r for r in rows if not r["recent"]]),
        ("positive", [r for r in rows if r["votes"]]),
        ("zero", [r for r in rows if not r["votes"]]),
        ("half", [r for r in rows if r["votes"] * 2 >= intent.DRAWS]),
    ):
        print(label, stats(group))
    if rows and "matches" in rows[0]:
        for key in ("matches", "majority"):
            for weak in (True, False):
                group = [r for r in rows if (r[key] < intent.REQUIRED) == weak]
                print(key, "poor fit", weak, stats(group))
                print(
                    key,
                    "zero with poor fit",
                    weak,
                    stats([r for r in group if not r["votes"]]),
                )


def setup(folder, fit):
    global nets, measure
    measure = fit
    games.ev.web.setup()
    nets = aftermath.load(folder) if folder else ()


def evaluate(item):
    return grade(item, games.ev.web.player, nets, fit=measure)


def run(output, paths, weights, workers, opponent, fit):
    if opponent == "human":
        if len(paths) != 1 or output:
            raise ValueError("only aggregate human results in memory")
        torch.set_num_threads(1)
        base = challenge140.load()[1].player
        frozen = aftermath.load(weights) if weights else ()
        data = [
            grade(item, base, frozen, fit=fit) for item in positions(paths[0], opponent)
        ]
    else:
        if not output:
            raise ValueError("need a new output path")
        with (
            output.open("x") as w,
            ProcessPoolExecutor(
                workers, initializer=setup, initargs=(weights, fit)
            ) as pool,
        ):
            data = []
            for path in paths:
                for line in pool.map(evaluate, positions(path, opponent)):
                    print(json.dumps(line), file=w, flush=True)
                    data.append(line)
    report(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--opponent", choices=("140", "061", "human"), default="140")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fit", action="store_true")
    run(**vars(parser.parse_args()))
