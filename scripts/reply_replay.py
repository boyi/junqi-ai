"""Isolate a first changed decision by reverting both seats to 039 afterwards."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import replay, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.probe import propose
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.exchange_pairs import change
from scripts.probe_replay import holdout
from scripts.probe_train import twins
from scripts.rescue_replay import finish


def init(model, base):
    global actor, old
    torch.set_num_threads(1)
    actor, old = map(load_actor, (model, base))


def isolate(rec, info):
    t = info["ply"] - 1
    v = decision(rec, t)
    move, alt = info["old"], info["move"]
    target = move[1]
    evidence = Evidence(v.history)
    if propose(v, move, Guard(v, evidence), neural_prior(old, v)) != alt:
        return dict(info, kind="defence")
    direct = alt[1] == target
    result = dict(info, kind="direct" if direct else "route")
    side = rec["players"].index("new")
    if not direct and t + 2 < len(rec["events"]):
        current = decision(rec, t + 2)
        options = [
            m for m in current.actions if m[1] == target and current.board[m[0]] == 1
        ]
        follow = rotate(rec["events"][t + 2][1:3], side)
        result.update(available=bool(options), follow=follow, cleared=follow in options)

    # Positions, alternatives and action probabilities are fixed before accessing labels.
    distribution = probabilities(actor, v)
    result["estimate"] = actor.search.distribution(evidence, v.history).tolist()[
        target
    ][10]
    board = rec["initial"]
    if side:
        board = [-x for x in reversed(board)]
    result["target"] = -board[target]

    def scores(world):
        if (
            probabilities(actor, Simulation(world, v.history).decision())
            != distribution
        ):
            raise ValueError("target identity altered policy")
        return [finish(world, v, m, old, old, 1)["score"] for m in (move, alt)]

    result["actual"] = scores(board)
    pair = twins(board, v, target, Random(472 + t), belongs=holdout)
    if pair:
        result["twin"] = scores(pair[int(board[target] != -11)])
    return result


def batch(path):
    rows = list(records(path))
    if len(rows) != 32:
        raise ValueError("expected 32 games")
    result = []
    rng = Random(492)
    for r in rows:
        replay(r)
    for i in range(0, 32, 4):
        for j in (0, 1):
            left, right = rows[i + j], rows[i + j + 2]
            if (
                left["initial"] != right["initial"]
                or left["first"] != right["first"]
                or left["players"] != right["players"][::-1]
            ):
                raise ValueError("expected model swap")
            info = change(left, right, actor, old, rng)
            if info:
                rec = left if left["game"] == info["game"] else right
                result.append(
                    dict(folder=path.parent.name, file=path.name, **isolate(rec, info))
                )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    paths = [f for folder in a.folders for f in sorted(folder.glob("*.jsonl"))]
    if not paths:
        p.error("no games")
    with ProcessPoolExecutor(
        a.workers, initializer=init, initargs=(a.model, a.base)
    ) as pool:
        for rows in pool.map(batch, paths):
            for r in rows:
                print(json.dumps(r), flush=True)
