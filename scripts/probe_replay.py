"""Compare the learned choice and always probing at the same archived 039 attacks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import bucket, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.probe import eligible, features, propose, value
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.probe_train import twins
from scripts.rescue_replay import finish, verify_suffix
from scripts.safe_replay import invariant


def init(model, base, other):
    global actor, baseline, opponent
    torch.set_num_threads(1)
    actor, baseline, opponent = map(load_actor, (model, base, other))


def holdout(board):
    return min(bucket(board[30:]), bucket([-x for x in board[:30][::-1]])) == 9


def compare(rec, t, move, alt, v, ev, prior):
    pred = actor.search.distribution(ev, v.history).tolist()
    j = move[1]
    x = features(v, move, alt, pred, prior)
    gain = value(actor.search.probe, x, balanced=actor.search.balanced_probe)
    dist = invariant(actor, v, Random(471))
    chosen = v.actions[dist.index(max(dist))]
    if chosen not in (move, alt):
        raise ValueError("unexpected defensive substitution")
    # Only the referee and post-game diagnostics now see either army.
    verify_suffix(rec, t, opponent, baseline)
    side = rec["players"].index("old")
    board = rec["initial"]
    if side:
        board = [-x for x in board[::-1]]
    after = finish(board, v, alt, baseline, opponent, 1)
    winner = rec["result"][0]
    r = {
        "game": rec["game"],
        "ply": t + 1,
        "move": move,
        "rank": v.board[move[0]],
        "alt": alt,
        "direct": alt[1] == j,
        "selected": chosen == alt,
        "net": pred[j][10],
        "gain": gain,
        "mine": board[j] == -11,
        "before": 0.5 if winner == 2 else int(side == winner),
        "after": after["score"],
        "plies": after["plies"],
    }
    pair = twins(board, v, j, Random(472 + t), belongs=holdout)
    if pair:
        other = pair[int(not r["mine"])]
        if probabilities(actor, Simulation(other, v.history).decision()) != dist:
            raise ValueError("target identity changed the decision")
        r["twin"] = [
            finish(other, v, m, baseline, opponent, 1)["score"] for m in (move, alt)
        ]
    return r


def first(rec):
    replay(rec)
    side = rec["players"].index("old")
    if not holdout(rec["initial"]):
        raise ValueError("expected paired test games")
    for t, (s, x, y, *_) in enumerate(rec["events"]):
        move = rotate((x, y), side)
        if s != side or move[1] >= 10:
            continue
        v = decision(rec, t)
        if not eligible(v, move):
            continue
        ev = Evidence(v.history)
        prior = neural_prior(actor, v)
        alt = propose(v, move, Guard(v, ev), prior)
        if alt:
            return compare(rec, t, move, alt, v, ev, prior)
    return None


def batch(path):
    rows = []
    for rec in records(path):
        row = first(rec)
        if row:
            rows.append({"folder": path.parent.name, "file": path.name, **row})
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "base", "opponent"):
        p.add_argument(name, type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    files = [f for d in args.folders for f in sorted(d.glob("*.jsonl"))]
    if not files:
        p.error("no games")
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.model, args.base, args.opponent)
    ) as pool:
        for rows in pool.map(batch, files):
            print(json.dumps(rows), flush=True)
