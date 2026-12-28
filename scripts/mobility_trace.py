"""Attribute changes in a deterministic match to successive substitutions for 039."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import replay, rotate
from junqi.models.policy import load_actor
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.counter_replay import prices
from scripts.mobility_replay import changes
from scripts.rescue_replay import finish
from scripts.safe_replay import invariant


def trace(rec, actor, base):
    replay(rec)
    side = rec["players"].index("new")
    substitutions = []
    for t, e in enumerate(rec["events"]):
        v = decision(rec, t)
        move = rotate(e[1:3], e[0])
        old = choose(base, v)
        if e[0] != side:
            if move != old:
                raise ValueError("unexpected opponent")
            continue
        p = invariant(actor, v, Random(t)) if move != old else probabilities(actor, v)
        if move != v.actions[p.index(max(p))]:
            raise ValueError("could not reproduce new policy")
        if old != move:
            actions = (old, move)
            substitutions.append(
                {
                    "ply": t + 1,
                    "old": old,
                    "move": move,
                    "ranks": [v.board[i] for i, j in actions],
                    "mobility": changes(actor, v, actions),
                    "exchange": prices(actor, v, actions),
                }
            )
    # Both players revert to 039 after the intervention. Before each subsequent
    # change the match has followed that very continuation without deviation.
    board = rec["initial"]
    if side:
        board = [-r for r in reversed(board)]
    previous = None
    for row in substitutions:
        v = decision(rec, row["ply"] - 1)
        if previous is None:
            previous = finish(board, v, row["old"], base, base, 1)["score"]
        score = finish(board, v, row["move"], base, base, 1)["score"]
        row.update(before=previous, after=score)
        previous = score
    winner = rec["result"][0]
    if substitutions and previous != (0.5 if winner == 2 else int(winner == side)):
        raise ValueError("terminal mismatch")
    return substitutions


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "base", "file"):
        p.add_argument(key, type=Path)
    p.add_argument("game", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    rec = next(r for r in records(a.file) if r["game"] == a.game)
    print(json.dumps(trace(rec, load_actor(a.model), load_actor(a.base))))
