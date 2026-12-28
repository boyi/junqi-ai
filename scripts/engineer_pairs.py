"""Swap policies from the first engineer recheck per archived layout."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.policy import load_actor
from junqi.search import posterior
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def targets(v):
    """Cheap public prefilter. Do not inspect the recorded move or its result."""
    reachable = {j for i, j in v.actions if v.board[i] == 1 and j < 10}
    return [
        (i, j)
        for i, j in v.actions
        if j in reachable and 7 <= v.board[i] <= 9 and v.board[j] == -13
    ]


@torch.no_grad()
def compare(v, base, candidate):
    moves = targets(v)
    if not moves:
        return
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    if not any(posterior.eligible(v, guard, m) for m in moves):
        return
    search = base.search
    pred = search.distribution(ev, v.history).tolist()
    revised = posterior.update(v, ev, pred, search.posterior, require_breach=False)
    if not any(revised[j][10] >= 0.5 for _, j in moves):
        return
    before = choose(base, v)
    after = choose(candidate, v)
    if before == after:
        return
    if before not in moves or before[1] != after[1] or v.board[after[0]] != 1:
        raise ValueError("unrelated divergence")
    for actor, move in [(base, before), (candidate, after)]:
        if best(v, invariant(actor, v, Random(60502))) != move:
            raise ValueError("inconsistent masked decision")
    return before, after, revised[before[1]][10]


def first(record, base, candidate):
    memories = [
        Memory(private_setup(record["initial"], p), p, record["first"]) for p in (0, 1)
    ]
    for t, event in enumerate(record["events"]):
        side = event[0]
        v = memories[side].decision()
        pair = compare(v, base, candidate)
        if pair:
            return side, t, v, pair
        for m in memories:
            m.push(event)


def finish(initial, v, move, actor, opponent):
    """Only the referee knows both armies. Return the entire public suffix."""
    sim = Simulation(initial, v.history)
    if sim.decision() != v:
        raise ValueError("inconsistent starting point")
    sim.move(move)
    while not sim.game.is_terminal():
        model = opponent if sim.game.current_player() else actor
        sim.move(choose(model, sim.decision()))
    return {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}


def run(paths, base, candidate):
    if (
        base.search.engineer
        or not base.search.stable_sampling
        or not candidate.search.engineer
    ):
        raise ValueError("expected stable control and engineer candidate")
    seen = set()
    for path in paths:
        for r in records(path):
            board = tuple(r["initial"])
            key = min(board, tuple(-x for x in reversed(board)))
            if key in seen:
                continue
            replay(r)
            found = first(r, base, candidate)
            if not found:
                continue
            seen.add(key)
            side, t, v, (before, after, mine) = found
            initial = [-x for x in board[::-1]] if side else list(board)
            yield {
                "group": path.parent.name,
                "file": path.name,
                "game": r["game"],
                "t": t,
                "side": side,
                "mine": mine,
                "moves": (before, after),
                "old": finish(initial, v, before, base, candidate),
                "new": finish(initial, v, after, candidate, base),
                "control": finish(initial, v, before, base, base),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    for row in run(args.paths, load_actor(args.base), load_actor(args.candidate)):
        print(json.dumps(row), flush=True)
