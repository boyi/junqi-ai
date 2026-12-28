"""Replay 042's first camp diversions with 043; change one move then revert to 039."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch
from junqi._engine import mobility_changes

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import BASES, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.balanced import sample
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.probe import propose
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.probe_replay import holdout
from scripts.probe_train import twins
from scripts.reply_risk import exits
from scripts.rescue_replay import finish
from scripts.safe_replay import invariant


def init(model, base):
    global actor, old
    torch.set_num_threads(1)
    actor, old = map(load_actor, (model, base))


def changes(actor, v, actions):
    ev = Evidence(v.history)
    pred = actor.search.distribution(ev, v.history).tolist()
    worlds = list(sample(v, ev, pred, tag="exchange", count=16))
    valid = [m for m in actions if m[1] not in BASES]
    coef, _ = actor.search.mobility
    delta = mobility_changes(v.board, worlds, valid, coef)
    by_move = dict(zip(valid, delta, strict=True))
    return [by_move.get(m) for m in actions]


def compare(rec, t):
    v = decision(rec, t)
    old_move = choose(old, v)
    target = old_move[1]
    ev = Evidence(v.history)
    step = propose(v, old_move, Guard(v, ev), neural_prior(old, v))
    if not step or step[1] == target:
        raise ValueError("expected a camp route")
    dist = invariant(actor, v, Random(431))
    move = v.actions[dist.index(max(dist))]
    actions = (old_move, step, move)
    info = {
        "old": old_move,
        "camp": step,
        "choice": move,
        "delta": changes(actor, v, actions),
        "exits": exits(v, target, step),
    }

    # Only now can the referee use the actual event and the private board.
    side = rec["players"].index("new")
    if rec["events"][t][0] != side or rotate(rec["events"][t][1:3], side) != step:
        raise ValueError("different diversion")
    board = rec["initial"]
    if side:
        board = [-x for x in reversed(board)]

    def scores(world):
        if probabilities(actor, Simulation(world, v.history).decision()) != dist:
            raise ValueError("identity swap altered action distribution")
        by_action = {
            m: finish(world, v, m, old, old, 1)["score"] for m in dict.fromkeys(actions)
        }
        return [by_action[m] for m in actions]

    info["actual"] = scores(board)
    info["mine"] = board[target] == -11
    pair = twins(board, v, target, Random(472 + t), belongs=holdout)
    if pair:
        info["twin"] = scores(pair[int(not info["mine"])])
    return info


def batch(job):
    folder, case = job
    if Path(case["file"]).name != case["file"]:
        raise ValueError("expected a batch filename")
    path = folder / case["file"]
    rec = list(records(path))[case["game"] - 1]
    replay(rec)
    info = compare(rec, case["ply"] - 1)
    for key in ("actual", "twin"):
        if info.get(key, [])[:2] != case.get(key, []):
            raise ValueError("could not reproduce reference continuation")
    return {
        "folder": folder.name,
        "file": path.name,
        "game": rec["game"],
        "ply": case["ply"],
        **info,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("games", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    jobs = [
        (a.games / f"reply-{g}", row)
        for g in ("six", "web", "scatter")
        for row in records(a.audit / f"replay-{g}.jsonl")
        if row["kind"] == "route"
    ]
    if not jobs:
        p.error("no camp diversions")
    with ProcessPoolExecutor(
        a.workers, initializer=init, initargs=(a.model, a.base)
    ) as pool:
        for row in pool.map(batch, jobs):
            print(json.dumps(row), flush=True)
