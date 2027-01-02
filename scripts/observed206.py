"""Aggregate only. Replay old opt-in decisions locally, never export game records."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge191
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import press206 as policy
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def trial(base, *args):
    seat = args[1]
    before, state = base.step(*args)
    after, post = policy.Player(base).step(*args)
    return rotate(before, seat), rotate(after, seat), state, post


def counts(base, b, f, h):
    own = private_setup(b, 0)
    mem = Memory(own, 0, f)
    a, t, line = games.orient(b, f, h, 1)
    totals = Counter(games=1)
    for k, e in enumerate(h):
        if not e[0]:
            totals["decisions"] += 1
            v = mem.decision()
            old = tuple(e[1:3])
            if policy.last(v, old) or policy.screened(v, old):
                totals["recorded_candidates"] += 1
                if policy.choose(v, old):
                    totals["recorded_offer"] += 1
            if any(policy.last(v, m) or policy.screened(v, m) for m in v.actions):
                totals["eligible_positions"] += 1
                result = trial(base, own, 0, f, h[:k])
                if trial(base, private_setup(a, 1), 1, t, line[:k]) != result:
                    raise ValueError("different decision on rotation")
                before, after, _, post = result
                if before != after:
                    totals[
                        "race" if isinstance(post, policy.OnCapture) else "pressure"
                    ] += 1
        mem.push(e)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base = challenge191.load()[1].player
    totals = Counter()
    for b, f, h in human(args.folder):
        totals.update(counts(base, b, f, h))
    print(json.dumps(totals, sort_keys=True))
