"""Compare two moves using the original observer's value after four searched plies."""

from dataclasses import dataclass
from functools import lru_cache
from math import fsum

import torch

from junqi.models import quiet_outcome as value
from junqi.search import paired_reserve as paired
from junqi.search.tree import Simulation

SEED = 15001
DEPTH = 4


def leaf(sim, encode):
    if sim.game.is_terminal():
        return (sim.game.get_rewards()[0] + 1) / 2
    if sim.game.current_player() != 1:
        raise ValueError("expected opponent's turn")
    board, _, quiet = sim.game.get_observation(0)
    return encode(tuple(board), tuple(sim.history), quiet)


def line(step, encode, v, q, b, protect, depth=DEPTH):
    sim = Simulation(b, v.history)
    if sim.game.is_terminal() or sim.game.current_player() or sim.decision() != v:
        raise ValueError("wrong root")
    sim.move(q.move if protect else q.old)
    extra = q.extra
    leaves = []
    for ply in range(1, depth + 1):
        if not sim.game.is_terminal():
            m, extra = step(sim.decision(), ply, DEPTH, protect, extra)
            sim.move(m)
        if ply % 2 == 0:
            leaves.append(leaf(sim, encode))
    return sim.prefix, tuple(leaves)


@torch.no_grad()
def explore(actor, nets, v, q, seed=SEED, audit=None, backwards=False, *, depth=DEPTH):
    if depth not in (2, DEPTH):
        raise ValueError("invalid search depth")
    if q.old == q.move:
        raise ValueError("identical alternatives")
    root = (value.direct(v, q.old), value.direct(v, q.move))
    boards = paired.sample(actor, nets, v, seed=seed)
    if len(boards) != paired.COUNT:
        raise ValueError("missing worlds")
    step = paired.policy(actor)
    encode = lru_cache(maxsize=64)(value.vector)
    results = {}
    for i in reversed(range(len(boards))) if backwards else range(len(boards)):
        for arm in (1, 0) if backwards else (0, 1):
            events, leaves = line(step, encode, v, q, boards[i], bool(arm), depth)
            if audit:
                audit(step, boards[i], arm, events, leaves)
            results[i, arm] = events, leaves
    return root, dict(sorted(results.items()))


def probabilities(nets, tree):
    root, results = tree
    if set(results) != {(i, a) for i in range(paired.COUNT) for a in range(2)}:
        raise ValueError("incomplete comparison")
    rows = dict.fromkeys(root)
    for _, leaves in results.values():
        for item in leaves:
            if isinstance(item, tuple):
                rows[item] = None
    scores = dict(zip(rows, value.predict(nets, list(rows)).tolist(), strict=True))
    scores.update({0.0: [1.0, 0.0, 0.0], 0.5: [0.0, 1.0, 0.0], 1.0: [0.0, 0.0, 1.0]})
    out = {"direct": [scores[x] for x in root]}
    levels = len(results[0, 0][1])
    if levels not in (1, 2) or any(
        len(leaves) != levels for _, leaves in results.values()
    ):
        raise ValueError("inconsistent depth")
    for d, k in enumerate(("two", "four")[:levels]):
        out[k] = []
        for a in range(2):
            p = [scores[results[i, a][1][d]] for i in range(paired.COUNT)]
            out[k].append([fsum(col) / len(p) for col in zip(*p, strict=True)])
    return out


def gain(pair):
    a, b = pair
    return (b[2] - a[2]) + 0.5 * (b[1] - a[1])


@dataclass
class Gate:
    nets: object
    models: list
    mode: str = "four"
    seed: int = SEED

    @torch.no_grad()
    def __call__(self, actor, v, q):
        if self.mode == "direct":
            p = value.predict(
                self.models, [value.direct(v, m) for m in (q.old, q.move)]
            ).tolist()
        else:
            depth = {"two": 2, "four": DEPTH}[self.mode]
            p = probabilities(
                self.models, explore(actor, self.nets, v, q, self.seed, depth=depth)
            )[self.mode]
        return gain(p) > value.MARGIN
