"""Local aggregate only. Independently reset plans at each opt-in prefix."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge191
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.pair209 import available, canonical
from junqi.search.rescue import Defence
from junqi.search.timing210 import MODES, Player, State, free
from scripts import duel210
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def trial(base, nets, own, seat, first, h):
    args = own, seat, first, h
    raw, state = base.step(*args)
    results = {}
    for mode in MODES:
        agent = Player(base, nets, mode)
        m, after = agent.step(*args)
        results[mode] = rotate(m, seat), after, agent.record
    return rotate(raw, seat), state, results


def stage(actor, v, move, post):
    if not available(v, move):
        return "other_action"
    if not isinstance(post, State) or not free(post):
        return "reserved"
    if canonical(actor, v, move):
        return "paired"
    g = Defence(v).guard
    if g.forced or g.danger or g.probes:
        return "urgent"
    if move not in g.allowed - g.waste - g.hangs - g.losses:
        return "outside"
    return "no_alternative_or_winning"


def count(base, nets, board, first, line):
    totals = Counter(games=1, prior=0, route=0, filtered=0)
    own = private_setup(board, 0)
    mem = Memory(own, 0, first)
    b, f, h = games.orient(board, first, line, 1)
    for k, e in enumerate(line):
        if not e[0]:
            totals["decisions"] += 1
            v = mem.decision()
            if any(available(v, m) for m in v.actions):
                totals["eligible"] += 1
                left = trial(base, nets, own, 0, first, line[:k])
                right = trial(base, nets, private_setup(b, 1), 1, f, h[:k])
                if left != right:
                    raise ValueError("changed on seat swap")
                old, post, results = left
                totals[stage(base.actor, v, old, post)] += 1
                totals["possible_pairs"] += int(available(v, old))
                for name, (move, _, record) in results.items():
                    totals[name] += int(move != old)
                    totals[name + "_triggers"] += int(record is not None)
        mem.push(e)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    player = challenge191.load()[1].player
    models = duel210.weights(a.old, a.new)
    total = Counter()
    for b, f, h in human(a.archive):
        total.update(count(player, models, b, f, h))
    print(json.dumps(total, sort_keys=True))
