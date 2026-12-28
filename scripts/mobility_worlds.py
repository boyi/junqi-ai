"""Compare a fixed pair of public moves with identical 039 play in compatible worlds."""

import argparse
import json
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import replay
from junqi.models.policy import load_actor
from junqi.search.balanced import assignments
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.teach_probe import best


def finish(sim, move, base):
    start = len(sim.history)
    sim.move(move)
    while not sim.game.is_terminal():
        sim.move(choose(base, sim.decision()))
    return {
        "score": (1 + sim.game.get_rewards()[0]) / 2,
        "end": sim.game.result()[1],
        "plies": len(sim.history) - start,
        "first": [event[:4] for event in sim.history[start : start + 6]],
    }


@torch.no_grad()
def compare(actor, base, rec, t, n):
    replay(rec)
    v = decision(rec, t)
    distributions = [probabilities(model, v) for model in (base, actor)]
    actions = [best(v, p) for p in distributions]
    if actions[0] == actions[1]:
        raise ValueError("expected different choices")
    ev = Evidence(v.history)
    pred = actor.search.distribution(ev, v.history).tolist()
    draws = assignments(v, ev, pred, tag="mobility-check", count=n)

    def pair(board):
        other = Simulation(board, v.history).decision()
        if (
            other != v
            or [probabilities(m, other) for m in (base, actor)] != distributions
        ):
            raise ValueError("incompatible position or hidden information leaked")
        return [finish(Simulation(board, v.history), m, base) for m in actions]

    scores = []
    seen = set()
    for ranks in draws:
        if tuple(ranks) in seen:
            continue
        seen.add(tuple(ranks))
        board = opening(v)
        for i, r in zip(ORIGINS, ranks, strict=True):
            board[i] = -r
        scores.append([x["score"] for x in pair(board)])
    actual = rec["initial"]
    if rec["events"][t][0]:
        actual = [-r for r in reversed(actual)]
    return {"moves": actions, "draws": n, "pairs": scores, "actual": pair(actual)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "base", "file"):
        p.add_argument(key, type=Path)
    for key in ("game", "ply"):
        p.add_argument(key, type=int)
    p.add_argument("--worlds", type=int, default=32)
    args = p.parse_args()
    torch.set_num_threads(1)
    rec = next(r for r in records(args.file) if r["game"] == args.game)
    print(
        json.dumps(
            compare(
                load_actor(args.model),
                load_actor(args.base),
                rec,
                args.ply - 1,
                args.worlds,
            )
        )
    )
