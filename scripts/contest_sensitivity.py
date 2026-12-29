"""Replay threshold ablations. Reuse an action prefix only while the choices agree."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.search.contest import assess
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.conditional_replay import changes
from scripts.contest_replay import inspect
from scripts.habit_audit import score
from scripts.teach_probe import best


def select(first, info, mode):
    if info is None:
        return first
    use = {
        "055": info.gain > 0.05,
        "positive": info.gain > 0,
        "always": True,
        "mine40": info.p >= 0.4,
    }
    return info.move if use[mode] else first


def potential(v, move):
    # A switch can only end on the very same square. Test both directions:
    # 055 may already have sent the engineer on the recorded line.
    i, j = move
    if (
        j >= 10
        or j in (1, 3)
        or v.board[j] != -13
        or v.moved[j]
        or v.board[i] not in (1, 7, 8, 9)
    ):
        return False
    ranks = {v.board[a] for a, b in v.actions if b == j}
    return 1 in ranks and bool(ranks & {7, 8, 9})


def continuation(initial, v, move, old, new, mode):
    sim = Simulation(initial, v.history)
    if sim.decision() != v:
        raise ValueError("referee view mismatch")
    sim.move(move)
    while not sim.game.is_terminal():
        current = sim.decision()
        scores = probabilities(old, current)
        first = best(current, scores)
        if not sim.game.current_player() and scores.count(max(scores)) == 1:
            first = select(first, assess(new.search, current, first), mode)
        sim.move(first)
    return (1 + sim.game.get_rewards()[0]) / 2


def alternatives(row, old, new):
    side = row["players"].index("new")
    pending = {"positive", "always", "mine40"}
    outcome = {}
    offers = []
    for t, e in enumerate(row["events"]):
        if e[0] != side:
            continue
        recorded = rotate(e[1:3], side)
        if recorded[1] >= 10:
            continue
        v = decision(row, t)
        if not potential(v, recorded):
            continue
        proposal = inspect(v, old, new)
        if proposal is None:
            if best(v, probabilities(old, v)) != recorded:
                raise ValueError("missed proposal")
            continue
        first, info, _, _ = proposal
        if select(first, info, "055") != recorded:
            raise ValueError("unexpected proposal on the recorded line")
        offers.append({"t": t, "first": first, **asdict(info)})
        for mode in sorted(pending):
            alternative = select(first, info, mode)
            if alternative == recorded:
                continue
            # The referee is only asked to continue after the fork is fixed.
            board = (
                row["initial"] if not side else [-x for x in reversed(row["initial"])]
            )
            outcome[mode] = continuation(board, v, alternative, old, new, mode)
            pending.remove(mode)
    original = score(row, side)
    return {
        "game": row["game"],
        "offers": offers,
        "055": original,
        **outcome,
        **dict.fromkeys(sorted(pending), original),
    }


def init(before, after):
    global old, new
    torch.set_num_threads(1)
    old, new = load_actor(before), load_actor(after)
    if new.search.contest_margin != 0.05:
        raise ValueError("compare the original 055 against 054H")


def batch(path):
    rows = list(records(path))
    list(changes(rows))
    return [alternatives(row, old, new) for row in rows]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.old, args.new)
    ) as pool:
        for path, rows in zip(args.paths, pool.map(batch, args.paths), strict=True):
            print(
                json.dumps(
                    {"group": path.parent.name, "file": path.name, "rows": rows}
                ),
                flush=True,
            )
