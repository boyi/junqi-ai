"""Replay a two-turn certificate in the game engine on hidden formation samples."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.models.policy import load_actor
from junqi.search import tempo
from junqi.search.intruder import decide
from junqi.search.recall import survey
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.check_draws import choose


def check_terminal(game):
    if not game.is_terminal():
        return False
    if game.get_rewards()[0] < 0:
        raise ValueError("covered position lost inside horizon")
    return True


def second_replies(sim, board):
    if check_terminal(sim.game):
        return 0
    position, side, quiet = sim.game.get_global_state()
    if side != 1:
        raise ValueError("wrong side")
    actions = sim.game.get_legal_actions()
    for move in actions:
        # Only one ply left. Replay from the start if the draw clock can matter.
        game = (
            Game.position(position, 1)
            if quiet < 69
            else Simulation(board, sim.history).game
        )
        game.step(move)
        check_terminal(game)
    return len(actions)


def continuation(actor, v, plan, total, deferred=None):
    d = Defence(v)
    held = d.check(v.actions, 1, True)
    if len(held) == len(v.actions):
        # No legal move could fail here. Exercise the wrapper with the first move.
        proposal = v.actions[0]
        total["all_safe"] += 1
    else:
        proposal = choose(actor, v)
        total["policy"] += 1
    if deferred is not None and len(held) != len(v.actions):
        response = tempo.decide(actor, v, proposal, tempo.Pending(plan, deferred))
    else:
        response = decide(actor, v, proposal, plan)
    total["different"] += int(response.move != proposal)
    if not held:
        total["conditional"] += 1
    return response.move


def exercise(actor, v, q, total, deferred=None):
    seen = {}
    samples = survey(v, v.history[-1][2], q.plan.ranks)
    if not samples or len(samples) != len(q.plan.ranks) * 3:
        raise ValueError("incomplete rank sample")
    total["roots"] += 1
    for b, s in samples:
        if s.decision() != v or -b[q.plan.token] not in q.plan.ranks:
            raise ValueError("bad hidden substitution")
        total["draws"] += 1
        s.move(q.move)
        if check_terminal(s.game):
            continue
        for threat in s.decision().actions:
            total["first"] += 1
            t = Simulation(b, v.history)
            t.move(q.move)
            t.move(threat)
            if check_terminal(t.game):
                continue
            u = t.decision()
            if u not in seen:
                seen[u] = continuation(actor, u, q.plan, total, deferred)
            t.move(seen[u])
            total["second"] += second_replies(t, b)


def run(base, trial, paths):
    torch.set_num_threads(1)
    actor = load_actor(base)
    total = Counter()
    for (n, row), rec in zip(grouped(paths), records(trial), strict=True):
        if rec["n"] != n or rec["key"] != row["key"]:
            raise ValueError("incorrect trial order")
        for game in rec["games"]:
            log = game["trace"][0]
            r = row["pair"][game["first"]]
            v = decision(r, log["t"])
            a = choose(actor, v)
            q = decide(actor, v, a)
            if (
                game["mode"] not in ("109", "110")
                or game["side"] != r["events"][log["t"]][0]
                or a != tuple(log["old"])
                or not q.plan
                or q.move != tuple(log["move"])
                or q.plan.ranks != tuple(log["covered"])
            ):
                raise ValueError("incorrect intervention")
            exercise(actor, v, q, total, a if game["mode"] == "110" else None)
            print(n + 1, total, flush=True)
    print("complete", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    run(**vars(p.parse_args()))
