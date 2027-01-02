"""Local aggregate of move changes on opt-in prefixes. No subsequent moves replayed."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge191
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.delta209 import load
from junqi.search import delta209 as policy
from junqi.search.pair209 import available
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def trial(base, nets, *args):
    old, state = base.step(*args)
    answers = []
    for confirm in (False, True):
        agent = policy.Player(base, nets, confirm=confirm)
        move, post = agent.step(*args)
        answers.append((rotate(move, args[1]), post, agent.change))
    return rotate(old, args[1]), state, answers


def counts(base, nets, b, f, h):
    own = private_setup(b, 0)
    mem = Memory(own, 0, f)
    a, t, line = games.orient(b, f, h, 1)
    totals = Counter(games=1)
    for k, e in enumerate(h):
        if not e[0]:
            totals["decisions"] += 1
            v = mem.decision()
            if any(available(v, m) for m in v.actions):
                totals["eligible"] += 1
                result = trial(base, nets, own, 0, f, h[:k])
                if result != trial(base, nets, private_setup(a, 1), 1, t, line[:k]):
                    raise ValueError("seat changed selection")
                old, _, choices = result
                totals["possible_pairs"] += int(available(v, old))
                for name, (m, _, change) in zip(
                    ("net", "confirmed"), choices, strict=True
                ):
                    if old != m:
                        totals[name] += 1
                        totals[name + "_hit"] += int(change[2].attack)
        mem.push(e)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    base = challenge191.load()[1].player
    nets = load(a.weights)
    total = Counter()
    for b, f, h in human(a.archive):
        total.update(counts(base, nets, b, f, h))
    print(json.dumps(total, sort_keys=True))
