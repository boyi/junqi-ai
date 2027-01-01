"""Price the next two opportunities to move, without using a fast terminal policy."""

from dataclasses import dataclass

import torch

from junqi.search import paired_reserve as pairs
from junqi.search.tree import Simulation


def low(step, v, q, b):
    sim = Simulation(b, v.history)
    if sim.game.is_terminal() or sim.game.current_player() or sim.decision() != v:
        raise ValueError("incompatible sample")
    sim.move(q.old)
    for ply in range(1, 5):
        if sim.game.is_terminal():
            return sim.game.get_rewards()[0] < 0
        u = sim.decision()
        if ply in (2, 4) and len({i for i, _ in u.actions}) < 2:
            return True
        if ply < 4:
            move, _ = step(u, ply, pairs.DEPTH, False, False)
            sim.move(move)
    return False


def majority(flags):
    hits = 0
    for n, flag in enumerate(flags, 1):
        hits += int(flag)
        if hits * 2 >= pairs.COUNT:
            return True, n
        if (hits + pairs.COUNT - n) * 2 < pairs.COUNT:
            return False, n
    raise ValueError("missing samples")


@torch.no_grad()
def forecast(actor, nets, v, q):
    boards = pairs.sample(actor, nets, v)
    if len(boards) != pairs.COUNT:
        raise ValueError("invalid sample count")
    step = pairs.policy(actor)
    return majority(low(step, v, q, b) for b in boards)


@dataclass
class Gate:
    nets: object

    def __call__(self, actor, v, q):
        return forecast(actor, self.nets, v, q)[0]
