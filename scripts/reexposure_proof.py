"""Count detectable threats independently of the opponent's private ability to exploit them."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import clean_capture
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts.reexposure_audit import free, positions
from scripts.reexposure_games import flip


def trace(own, seat, f, h):
    a = Memory(own, seat, f)
    b = Memory(own[::-1], seat ^ 1, 1 - f)
    for t, event in enumerate(h):
        if event[0] == seat:
            v = a.decision()
            if b.decision() != v:
                raise ValueError("seat mismatch")
            g = Guard(v, Evidence(v.history))
            m = rotate(tuple(event[1:3]), seat)
            taking = {rotate(q, seat) for q in clean_capture.available(g)}
            losing = set()
            if not v.board[m[1]] and v.quiet < 69:
                losing = {rotate(q, seat) for q in clean_capture.conceded(g, m)}
            yield t, (taking, losing)
        a.push(event)
        b.push(reverse(event))


def rows(b, f, h):
    known = {}
    for side in (0, 1):
        known.update(trace(private_setup(b, side), side, f, h))
    env = Game(b, f)
    for t, e in enumerate(h):
        board, side, quiet = env.get_global_state()
        options = env.get_legal_actions()
        take, give = known[t]
        # Grade an unplayed clean capture just like a played one. Orient the
        # referee board to match free(), whose attacker is always side 1.
        rev = 1 - side
        oriented = flip(board) if rev else board
        legal = [rotate(a, rev) for a in options]
        valid = {rotate(a, rev) for a in free(oriented, legal, officers=False)}
        if not take <= valid:
            raise ValueError("unverified free capture")
        if env.step(tuple(e[1:3])) != list(e):
            raise ValueError("bad replay")
        if not side and take:
            yield "attack", t, take, tuple(e[1:3]) in take
        if side or e[3] or env.is_terminal():
            continue
        truth = free(env.get_global_state()[0], env.get_legal_actions())
        if not give <= truth:
            raise ValueError("unverified exposure")
        if not truth:
            continue
        other = known[t + 1][0]
        actual = tuple(h[t + 1][1:3])
        for label, opportunities in (
            ("true", truth),
            ("ours", give),
            ("theirs", truth & other),
            ("both", give & other),
        ):
            if opportunities:
                yield label, t, opportunities, actual in opportunities
                if t >= 8 and quiet < 60:
                    yield "window_" + label, t, opportunities, actual in opportunities
    if not env.is_terminal():
        raise ValueError("unfinished")


def count(items):
    c = Counter(games=0)
    for b, f, h in items:
        c["games"] += 1
        for name, _, _, hit in rows(b, f, h):
            c[name] += 1
            c[name + "_taken"] += hit
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("opponent", choices=("140", "061", "human"))
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(count(positions(args.path, args.opponent)), sort_keys=True))
