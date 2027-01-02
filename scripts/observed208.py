"""Count opportunities on opt-in histories in place. No counterfactual human scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge191
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import sample208 as policy
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def trial(base, own, seat, first, line):
    args = own, seat, first, line
    before, state = base.step(*args)
    reference = rotate(before, seat)
    selected = []
    for n in (1, 5):
        agent = policy.Player(base, n)
        move, post = agent.step(*args)
        selected.append((rotate(move, seat), post, agent.change))
    return reference, state, selected


def counts(base, b, f, h):
    own = private_setup(b, 0)
    mem = Memory(own, 0, f)
    a, t, line = games.orient(b, f, h, 1)
    totals = Counter(games=1)
    for k, e in enumerate(h):
        if not e[0]:
            totals["decisions"] += 1
            v = mem.decision()
            if any(policy.available(v, m) for m in v.actions):
                totals["eligible_positions"] += 1
                result = trial(base, own, 0, f, h[:k])
                if trial(base, private_setup(a, 1), 1, t, line[:k]) != result:
                    raise ValueError("different decision on rotation")
                old, _, choices = result
                totals["quiet_191"] += int(policy.available(v, old))
                for name, (m, _, _) in zip(("one", "five"), choices, strict=True):
                    totals[name] += int(m != old)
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
