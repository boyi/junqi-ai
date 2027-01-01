"""Host-only simulated continuations from public prefixes. No future human moves."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi import challenge140
from junqi.envs.game import Memory, private_setup
from junqi.search import advance140, front_cover, paired_reserve
from junqi.search.handoff import State
from scripts import cost_stress, riposte_audit
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged
from scripts.reexposure_audit import human


@torch.no_grad()
def stress(base, model, v, f, h, q):
    boards = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=16813)
    if len(boards) != 12:
        raise ValueError("incomplete sample")
    stats = Counter(prefixes=1)
    for b in boards:
        args = list(unchanged(v, b, f, h))
        match.verify_choice(base, args, None, (q.attack, advance140.State()))
        match.verify_choice(
            front_cover.Player(base, model), args, None, (q.camp, State(decided=True))
        )
        line, y = cost_stress.play(base, b, f, h, q.attack)
        _, z = cost_stress.play(base, b, f, h, q.camp)
        ref = Game(b, f)
        for e in h:
            ref.step(tuple(e[1:3]))
        outcomes = riposte_audit.labels(ref.get_global_state()[0], line, 0)
        stats.update(
            draws=1,
            attack=y,
            camp=z,
            gain=int(z > y),
            loss=int(z < y),
            same=int(outcomes["same"]),
            bad=int(outcomes["bad"]),
        )
    return stats


@torch.no_grad()
def evaluate(base, model, records):
    total = Counter()
    for b, f, h in records:
        own = private_setup(b, 0)
        mem = Memory(own, 0, f)
        for t, e in enumerate(h):
            if not e[0] and front_cover.eligible(mem.board, mem.moved, tuple(e[1:3])):
                v = mem.decision()
                ref, state = base.step(own, 0, f, h[:t])
                if ref == tuple(e[1:3]) and state == advance140.State():
                    q = front_cover.offer(base, model, v, ref)
                    if q:
                        total.update(stress(base, model, v, f, h[:t], q))
            mem.push(e)
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("model", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    head = json.loads(a.model.read_text())["full"]
    print(json.dumps(evaluate(base, head, human(a.folder)), sort_keys=True))
