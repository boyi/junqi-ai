"""Compare two moves on the same sampled worlds using the pre-move view only."""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

from junqi.agents.baselines import rule
from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.joint import Joint
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records


def finish(board, v, move, actors):
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("sample changed the observations")
    sim.move(move)
    while not sim.game.is_terminal():
        obs = sim.decision()
        actor = actors[sim.game.current_player()]
        if actor is rule:
            index = rule(obs)
        else:
            weights = probabilities(actor, obs)
            index = weights.index(max(weights))
        sim.move(obs.actions[index])
    return (1 + sim.game.get_rewards()[0]) / 2


@torch.no_grad()
def compare(v, moves, search, actors, samples, seed, *, second_ours=None):
    if samples < 1 or moves[0] == moves[1] or any(a not in v.actions for a in moves):
        raise ValueError("need positive sample count and two distinct legal moves")
    e = Evidence(v.history)
    raw = search.distribution(e, v.history)
    joint = Joint(e, raw, search.joint) if search.joint is not None else None
    sampler = Sampler(e, joint.rows if joint else raw.tolist())
    rng = Random(seed)
    scores = []
    second = actors if second_ours is None else (second_ours, actors[1])
    for _ in range(samples):
        board = opening(v)
        for i, rank in sampler.draw(rng, joint).items():
            board[i] = -rank
        scores.append([finish(board, v, moves[0], actors), finish(board, v, moves[1], second)])
    a, b = np.array(scores).T
    return dict(
        separate_policies=second_ours is not None,
        moves=moves,
        samples=samples,
        mean=[a.mean(), b.mean()],
        first_better=int((a > b).sum()),
        second_better=int((a < b).sum()),
        ties=int((a == b).sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--game", type=int, required=True)
    p.add_argument("--ply", type=int, required=True, help="one-based ply to branch before")
    p.add_argument("--moves", nargs=4, type=int, required=True, help="two canonical src dst pairs")
    p.add_argument("--belief", default="junqi/web/joint.json")
    p.add_argument("--ours", default="junqi/web/coverage.json")
    p.add_argument("--second-ours", help="continue the second branch with this policy")
    p.add_argument("--opponent", default="junqi/web/tactic010.pt", help="checkpoint or rule")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=260013)
    args = p.parse_args()
    torch.set_num_threads(1)
    rec = next((r for r in records(args.path) if r["game"] == args.game), None)
    if rec is None or not 1 <= args.ply <= len(rec["events"]):
        p.error("unknown game or ply")
    v = decision(rec, args.ply - 1)
    actors = load_actor(args.ours), rule if args.opponent == "rule" else load_actor(args.opponent)
    moves = (tuple(args.moves[:2]), tuple(args.moves[2:]))
    search = load_actor(args.belief).search
    second = load_actor(args.second_ours) if args.second_ours else None
    print(json.dumps(compare(v, moves, search, actors, args.samples, args.seed, second_ours=second)))
