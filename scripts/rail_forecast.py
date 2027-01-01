"""Hold sampled deployments and root moves fixed. Measure the rollout policy alone."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import early, matched, opening_vote, paired
from junqi.search.reflection import action, flip
from junqi.search.tree import Simulation
from scripts import early_predict, rail_case
from scripts import reexposure_games as games

ROOTS = ((41, 36), (40, 36))


def bombs(b, h, first=0):
    mem = Memory(private_setup(b, 0), 0, first)
    used = 0
    for e in h:
        s, i, _, c, *_ = e
        used += not s and mem.board[i] == 10 and c == 3
        mem.push(e)
    return used


def actor_at(base, k):
    return base.actor.search.replies if k <= 3 else base.actor


def advance(base, k, sims, policy):
    if policy is None:
        paired.advance(actor_at(base, k), sims)
    else:
        policy.advance(base.actor, sims)


@torch.no_grad()
def sample(base, bank, *, policy=None):
    v = reconstruct(rail_case.OWN, 0, 0, [])
    u = opening_vote.mirror(v)
    moves = ROOTS
    if v.board > u.board:
        v, u = u, v
        moves = tuple(map(action, moves))
    boards, n = early.draws(base, v, u, bank)
    if n != len(boards):
        raise ValueError("incomplete opening bank")
    for mirrored, (z, ms, worlds) in enumerate(
        (
            (v, moves, boards),
            (u, tuple(map(action, moves)), [list(flip(b)) for b in boards]),
        )
    ):
        sims = list(matched.starts(z, *ms, worlds))
        for k in range(2, 9):
            advance(base, k, sims, policy)
        for i, s in enumerate(sims):
            yield (
                mirrored,
                i // 2,
                i % 2,
                worlds[i // 2],
                ms[i % 2],
                list(map(list, s.prefix)),
            )


def full(base, b, seat, m):
    """Conditional on the first move. No pending plans before step two."""
    game = Game(b, seat)
    own = [private_setup(b, s) for s in range(2)]
    plans = [None, None]
    line = [game.step(rotate(m, seat))]
    while len(line) < 8 and not game.is_terminal():
        s = game.current_player()
        move, plans[s] = base.step(own[s], s, seat, line, plans[s])
        line.append(game.step(move))
    return line


@torch.no_grad()
def verified(base, b, m):
    h = full(base, b, 0, m)
    other, seat, expected = games.orient(b, 0, h, 1)
    if full(base, other, seat, m) != expected:
        raise ValueError("different physical seat")
    return h


@torch.no_grad()
def compare(job):
    base = games.ev.web.player
    return assess(base, job, verified(base, job[3], job[4]), None)


def assess(base, job, h, policy):
    mirror, index, option, b, _m, fast = job
    if h[0] != fast[0]:
        raise ValueError("different start")
    # Also score one-step predictions conditioned on the 140 histories.
    mem = Memory(private_setup(b, 0), 0, 0)
    hits = []
    for k, e in enumerate(h, 1):
        if k > 1:
            sim = Simulation(b, mem.history)
            advance(base, k, [sim], policy)
            hits.append(list(sim.prefix[-1]) == e)
        mem.push(e)
    return {
        "mirror": mirror,
        "index": index,
        "option": option,
        "fast": bombs(b, fast),
        "full": bombs(b, h),
        "same": [a == b0 for a, b0 in zip(fast, h)],
        "conditioned": hits,
    }


def report(rows):
    for option in range(2):
        part = [r for r in rows if r["option"] == option]
        print(option, len(part), Counter((r["fast"], r["full"]) for r in part))
        for k in range(2, 9):
            sub = [r for r in part if len(r["conditioned"]) >= k - 1]
            print(
                k,
                len(sub),
                sum(len(r["same"]) >= k and all(r["same"][:k]) for r in sub),
                sum(r["conditioned"][k - 2] for r in sub),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.ev.web.setup()
    _, bank = early_predict.assets(a.model)
    jobs = list(sample(games.ev.web.player, bank))
    games.write(a.output, a.workers, compare, jobs)
    with a.output.open() as stream:
        report(list(map(json.loads, stream)))
