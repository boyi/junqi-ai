"""Two continuation policies, identical openings, decisions, and two candidate moves."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import bucket, private_setup, reconstruct, rotate
from junqi.formation_pool import SPLITS
from junqi.models.regroup import OPENING
from scripts import regroup_search as search
from scripts import regroup_transfer as transfer
from scripts.assault_games import FAMILIES
from scripts.check_draws import choose
from scripts.crossed_pairs import identity
from scripts.flag_probe_trial import play


def schedule(path, repeats):
    """Screen on opportunity alone. Use at most one initiative per train board."""
    if repeats < 1:
        raise ValueError("empty train schedule")
    groups = defaultdict(list)
    seen = set()
    with path.open() as f:
        for r in map(json.loads, f):
            a, b = r["families"]
            if a not in FAMILIES or b not in FAMILIES:
                raise ValueError("unknown formation")
            for half in halves(r["board"]):
                key = identity(half)
                if bucket(half) not in SPLITS["train"] or key in seen:
                    raise ValueError("train layout repeated or in wrong partition")
                seen.add(key)
            choices = {d["first"] for d in r["cases"]}
            if not choices.issubset({0, 1}):
                raise ValueError("unexpected initiative")
            if choices:
                first = min(choices, key=lambda p: (len(groups[a, b, p]), p))
                groups[a, b, first].append((r["n"], (a, b), r["board"], first))
    for j in range(repeats):
        for a in FAMILIES:
            for b in FAMILIES:
                for first in (0, 1):
                    rows = groups[a, b, first]
                    if j >= len(rows):
                        raise ValueError("incomplete train schedule")
                    yield rows[j]


def halves(board):
    return board[30:], [-x for x in board[:30][::-1]]


def fork(base, board, first):
    """Play from the opening. Stop before the first eligible action is executed."""
    game = Game(board, first)
    setups = [private_setup(board, p) for p in (0, 1)]
    line = []
    trial = search.Trial(base)
    state = None
    while len(line) < OPENING and not game.is_terminal():
        p = game.current_player()
        if p == 0:
            move, state = trial.step(setups[p], p, first, line, state)
            if trial.trace:
                (d,) = trial.trace
                if d["t"] != len(line) or d["moves"][1] != move:
                    raise ValueError("offer drift")
                return line, d, state.base
        else:
            v = reconstruct(setups[p], p, first, line)
            move = rotate(choose(base.actor, v), p)
        line.append(game.step(move))
    return line, None, None


class Continue:
    """Force exactly the root action. Preserve 124's state on the searched arm."""

    def __init__(self, actor, at, action, base=None, state=None):
        self.actor = actor
        self.at = at
        self.action = action
        self.base = base
        self.state = state

    def step(self, own, side, first, events, pending=None):
        if len(events) == self.at:
            return rotate(self.action, side), self.state
        if self.base is not None:
            return self.base.step(own, side, first, events, pending)
        v = reconstruct(own, side, first, events)
        return rotate(choose(self.actor, v), side), None


def branches(board, first, prefix, moves, base=None, state=None, seat=0):
    actor = base.actor if base is not None else transfer.actor
    results = []
    for m in moves:
        player = Continue(actor, len(prefix), tuple(m), base, state)
        line, score = play(player, board, first, seat, prefix=prefix)
        if tuple(line[len(prefix)][1:3]) != tuple(m):
            raise ValueError("changed root action")
        results.append((line, score))
    return results


@torch.no_grad()
def match(job):
    n, family, board, first = job
    base = search.reserve.player
    prefix, d, state = fork(base, board, first)
    row = {
        "n": n,
        "families": family,
        "board": board,
        "first": first,
        "prefix": prefix,
        "case": d,
    }
    if d is not None:
        args = board, first, prefix, d["moves"]
        row["searched"] = branches(*args, base, state)
        row["fast"] = branches(*args)
    return row


def run(source, output, repeats, workers):
    jobs = list(schedule(source, repeats))
    count = 0
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=transfer.setup) as pool,
    ):
        for n, r in enumerate(pool.map(match, jobs), 1):
            count += int(r["case"] is not None)
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            print(n, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
