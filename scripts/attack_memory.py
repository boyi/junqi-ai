"""Post-game test: vary dead enemy identities but keep the live board fixed."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import replay, rotate
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from scripts.check_draws import choose
from scripts.relay_replay import continuation
from scripts.verify_containment import load_pair, read_run


def initial_positions(actor, v, current, count, seed):
    """No posterior interpretation. One fixed hidden position, many compatible histories."""
    e = Evidence(v.history)
    fixed = {token: -current[cell] for cell, token in e.at.items()}
    sampler = Sampler(e, actor.search.distribution(e, v.history).tolist())
    rng, seen = Random(seed), set()
    for _ in range(100 * count):
        ranks = sampler.draw(rng, fixed=fixed)
        initial = opening(v)
        for t, r in ranks.items():
            initial[t] = -r
        if tuple(initial) in seen:
            continue
        sim = Simulation(initial, v.history)
        if sim.decision() != v or sim.game.get_global_state()[0] != current:
            raise ValueError("changed observation or final board")
        seen.add(tuple(initial))
        yield initial
        if len(seen) == count:
            return
    raise ValueError("insufficient distinct compatible private histories")


def recheck(new, old, game, ply, count, seed):
    side = game["players"].index("a")
    if not 1 <= ply <= len(game["events"]) or game["events"][ply - 1][0] != side:
        raise ValueError("expected challenger decision")
    v = decision(game, ply - 1)
    moves = [choose(actor, v) for actor in (old, new)]
    if moves[0] == moves[1] or moves[1] != rotate(game["events"][ply - 1][1:3], side):
        raise ValueError("expected a changed decision")
    # Only this post-game diagnostic sees the live material. It is never
    # used to propose or re-rank an action in a game.
    current = replay(game, ply - 1).get_global_state()[0]
    if side:
        current = [-r for r in current[::-1]]
    for initial in initial_positions(new, v, current, count, seed):
        yield [continuation(initial, v, m, new, old) for m in moves]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("candidate", "base", "run"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--game", type=int, required=True)
    p.add_argument("--ply", type=int, required=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--seed", type=int, default=411995)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "attack")
    games = read_run(args.run, "b")[0]
    if not 1 <= args.game <= len(games) or args.count < 1:
        p.error("invalid game or sample size")
    for lines in recheck(new, old, games[args.game - 1], args.ply, args.count, args.seed):
        print(json.dumps(lines), flush=True)
