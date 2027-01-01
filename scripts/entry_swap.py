"""Counterfactual B2/B3 swaps under identical public histories, with full replies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import reconstruct
from junqi.search.advance140 import State
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from scripts import entry_search as search

ev = search.ev
ROOTS = Path(__file__).parents[1] / "tests/entry_approaches.json"


def armies(v, rank):
    """The referee swaps exactly two unrevealed, unmoved enemy units."""
    e = Evidence(v.history, stable_sampling=True)
    if v.board[1] != -12 or (e.at.get(6), e.at.get(7)) != (6, 7):
        raise ValueError("need a live B2/B3 pair at the A2 flag")
    assignment = Sampler(e, [[1] * 12] * 25).draw(
        Random(14300 + rank), fixed={6: 11, 7: rank}
    )
    a = opening(v)
    for cell, piece in assignment.items():
        a[cell] = -piece
    b = a.copy()
    b[6], b[7] = b[7], b[6]
    if [k for k in range(60) if a[k] != b[k]] != [6, 7]:
        raise ValueError("expected two different identities")
    for army in (a, b):
        sim = Simulation(army, v.history)
        if sim.game.is_terminal() or sim.decision() != v:
            raise ValueError("not the same observation")
    return a, b


@torch.no_grad()
def compare(job):
    case, rank, other = job
    h, first = case["events"], case["first"]
    own = [0] * 30 + case["own"]
    v = reconstruct(own, 0, first, h)
    base = ev.web.player
    wait, state = base.step(own, 0, first, h)
    c = search.play.entry.accelerate(base.actor, v, wait)
    if not c or c.attack[1] != 6 or state != State() or not search.play.safe(v, c):
        raise ValueError("expected an independent B2 clearance")
    b = armies(v, rank)[other]
    rec = {
        "group": case["group"],
        "game": case["game"],
        "rank": rank,
        "mine": 7 if other else 6,
    }
    for key, agent, expected in (
        ("wait", base, c.wait),
        ("attack", search.play.Player(base), c.attack),
    ):
        paths = []
        for seat in (0, 1):
            line, y = ev.arena.play(agent, b, first, seat, prefix=h)
            if (
                tuple(line[len(h)][1:3]) != expected
                or ev.arena.result(b, first, line) != y
            ):
                raise ValueError("unexpected decision or result")
            paths.append((line[len(h) :], y))
        if paths[0] != paths[1]:
            raise ValueError("seat changed the line")
        rec[key], rec[key + "_score"] = paths[0]
    return rec


def run(output, workers):
    jobs = [
        (case, rank, other)
        for case in json.loads(ROOTS.read_text())
        for rank in (1, 4, 7, 10)
        for other in (False, True)
    ]
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for r in pool.map(compare, jobs):
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            print(
                *[
                    r[k]
                    for k in (
                        "group",
                        "game",
                        "rank",
                        "mine",
                        "wait_score",
                        "attack_score",
                    )
                ],
                len(r["wait"]),
                len(r["attack"]),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
