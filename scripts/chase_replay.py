"""Post-hoc test of the two early bomb trades in game 11. No opponent ranks in selection."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import paired_reserve, pursuit
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from scripts import cost_stress
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged

COUNT = 12
SEED = 16531
TIMES = (4, 6)


def alternate(actor, v, move):
    check(v)
    if move not in v.actions or v.board[move[0]] != 10 or not v.board[move[1]]:
        raise ValueError("expected a bomb attacking a piece")
    guard = Guard(v, Evidence(v.history))
    candidates = [
        a
        for a in v.actions
        if not v.board[a[1]] and a in guard.allowed and not conceded(guard, a)
    ]
    safe = sorted(pursuit.screen(v, move, candidates))
    held = Defence(v, guard).check(safe, 3, True)
    prior = neural_prior(actor, v)
    return max(
        (a for a in candidates if a in held), key=lambda a: prior[v.actions.index(a)]
    )


def jobs(source):
    schedule = list(games.stream(source))
    game = schedule[10]
    if (game["group"], game["game"], game["first"]) != ("165", 11, 0):
        raise ValueError("expected game 11")
    for i in range(-1, COUNT):
        for t in TIMES:
            # Only the referee for the original pair gets the original opening.
            yield (
                t,
                i,
                private_setup(game["board"], 0),
                game["events"][:t],
                game["events"][t][1:3],
                game["board"] if i == -1 else None,
            )


@torch.no_grad()
def run(job):
    t, i, own, h, old, board = job
    base = games.ev.web.player
    v = reconstruct(own, 0, 0, h)
    m = tuple(old)
    a = alternate(base.actor, v, m)
    if i >= 0:
        worlds = paired_reserve.sample(
            base.actor, base.base.nets, v, seed=SEED, count=COUNT
        )
        if len(worlds) != COUNT:
            raise ValueError("missing samples")
        board = worlds[i]
    root = base.step(own, 0, 0, h)
    if root[0] != m:
        raise ValueError("different reference")
    for args in unchanged(v, board, 0, h):
        reply, plan = base.step(*args)
        if (rotate(reply, args[1]), plan) != root or alternate(
            base.actor, reconstruct(*args), m
        ) != a:
            raise ValueError("different decision")
    arms = []
    for move in (m, a):
        line, y = cost_stress.play(base, board, 0, h, move)
        arms.append([y, len(line) + t, line[1] if len(line) > 1 else None, line[-1]])
    return {"t": t, "i": i, "old": m, "new": a, "arms": arms}


def report(path):
    totals = {t: Counter() for t in TIMES}
    seen = {}
    with path.open() as f:
        keys = ((t, i) for i in range(-1, COUNT) for t in TIMES)
        for (t, i), r in zip(keys, map(json.loads, f), strict=True):
            if (r["t"], r["i"]) != (t, i) or seen.setdefault(t, r["new"]) != r["new"]:
                raise ValueError("misaligned decision")
            if i < 0:
                print("recorded board", r)
                continue
            left, right = r["arms"]
            totals[t].update(
                old=left[0],
                new=right[0],
                gain=int(left[0] < right[0]),
                loss=int(left[0] > right[0]),
            )
    for t, c in totals.items():
        print(t + 1, dict(c))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opts = p.parse_args()
    games.write(opts.output, opts.workers, run, jobs(opts.source))
    report(opts.output)
