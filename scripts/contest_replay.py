"""Matched counterfactuals for disputed rear cells. Referee boards enter last."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.search.contest import assess
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.conditional_replay import changes
from scripts.engineer_pairs import finish
from scripts.formation_twins import swap_mine
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def inspect(v, old, new):
    before = probabilities(old, v)
    first = best(v, before)
    if before.count(max(before)) != 1:
        return None
    info = assess(new.search, v, first)
    if info is None:
        return None
    rng = Random(83405 + len(v.history))
    scores = [invariant(m, v, rng) for m in (old, new)]
    changed = best(v, scores[1]) != first
    if (
        scores[0] != before
        or changed != (info.gain > new.search.contest_margin)
        or (changed and best(v, scores[1]) != info.move)
    ):
        raise ValueError("failed masked decision replay")
    return first, info, changed, scores


def play_out(board, v, move, old):
    line = finish(board, v, move, old, old)
    sim = Simulation(board, v.history)
    for event in line["events"]:
        sim.move(rotate(event[1:3], event[0]))
        if sim.prefix[-1] != tuple(event):
            raise ValueError("invalid counterfactual suffix")
    if (
        not sim.game.is_terminal()
        or (1 + sim.game.get_rewards()[0]) / 2 != line["score"]
    ):
        raise ValueError("invalid terminal score")
    return line


def evaluate(old, new, r, t, proposal):
    first, info, changed, scores = proposal
    v = decision(r, t)
    p = r["events"][t][0]
    initial = r["initial"] if not p else [-x for x in r["initial"][::-1]]
    twin = swap_mine(initial, v, first[1])
    worlds = []
    for b in (initial, twin):
        if b is None:
            continue
        other = Simulation(b, v.history).decision()
        if (
            other != v
            or [probabilities(m, other) for m in (old, new)] != scores
            or assess(new.search, other, first) != info
        ):
            raise ValueError("hidden army affected decision or estimate")
        lines = [play_out(b, v, move, old) for move in (first, info.move)]
        worlds.append({"b": b, "lines": lines})
    return {
        "first": first,
        "estimate": asdict(info),
        "changed": changed,
        "worlds": worlds,
    }


def fork(old, new, r, t, moves):
    proposal = inspect(decision(r, t), old, new)
    if (
        proposal is None
        or not proposal[2]
        or (proposal[0], proposal[1].move) != tuple(map(tuple, moves))
    ):
        raise ValueError("did not reproduce the two actions")
    return evaluate(old, new, r, t, proposal)


def archive(old, new, rows):
    """First eligible 054H decision at a recorded senior hit per opening."""
    for offset in range(0, len(rows), 4):
        for r in rows[offset : offset + 4]:
            for t, e in enumerate(r["events"]):
                m = rotate(e[1:3], e[0])
                i, j = m
                if j >= 10 or j in (1, 3):
                    continue
                v = decision(r, t)
                if not (
                    7 <= v.board[i] <= 9
                    and v.board[j] == -13
                    and not v.moved[j]
                    and any(b == j and v.board[a] == 1 for a, b in v.actions)
                ):
                    continue
                proposal = inspect(v, old, new)
                if proposal is not None and proposal[0] == m:
                    yield {
                        "game": r["game"],
                        "p": e[0],
                        "t": t,
                        **evaluate(old, new, r, t, proposal),
                    }
                    break
            else:
                continue
            break


def init(before, after):
    global old, new
    torch.set_num_threads(1)
    old, new = load_actor(before), load_actor(after)


def job(path, archived):
    rows = list(records(path))
    # Validate the four games per opening before comparing their decisions.
    events = list(changes(rows))
    if archived:
        return list(archive(old, new, rows))
    return [
        {**x, **fork(old, new, rows[x["game"] - 1], x["t"], x["ms"])} for x in events
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.old, args.new)
    ) as pool:
        for path, items in zip(
            args.paths,
            pool.map(job, args.paths, [args.archive] * len(args.paths)),
            strict=True,
        ):
            for row in items:
                print(
                    json.dumps({"group": path.parent.name, "file": path.name, **row}),
                    flush=True,
                )
