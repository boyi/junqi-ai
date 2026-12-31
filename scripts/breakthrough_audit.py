"""Replay every feasible live enemy assignment and every legal response.

This is a referee-side check on the five small regression cases. Share a
single action per public transcript, including across hidden assignments.
"""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import reconstruct
from junqi.search import breakthrough as bt
from junqi.search import finish
from junqi.search.evidence import Evidence
from junqi.search.sampling import match, opening, supported
from junqi.search.tree import Simulation


def cases(path):
    for r in json.loads(path.read_text()):
        if set(r) != {"events", "own", "old"}:
            raise ValueError("expected private opening and public prefix")
        yield (
            reconstruct([0] * 30 + r["own"], 0, r["events"][0][0], r["events"]),
            tuple(r["old"]),
        )


def formations(v):
    """One opening per distinct live assignment compatible with the prefix."""
    ev = Evidence(v.history)
    known = supported(ev)
    cells = sorted(k for k, r in known.items() if len(r) > 1)
    for values in product(*(sorted(known[i]) for i in cells)):
        prefs = ev.options.copy()
        for cell, rank in zip(cells, values, strict=True):
            prefs[ev.at[cell]] = (rank,)
        try:
            army = match(prefs, sorted(prefs, key=lambda k: len(prefs[k])))
        except ValueError:
            continue
        initial = opening(v)
        for i, rank in army.items():
            initial[i] = -rank
        sim = Simulation(initial, v.history)
        if sim.game.is_terminal() or sim.decision() != v:
            raise ValueError("failed to replay a compatible army")
        yield initial, tuple(sim.game.get_global_state()[0])


def armies(v):
    for _, live in formations(v):
        yield live


def audit(v, plan, *, paths=None):
    if not plan or plan.previous != v:
        raise ValueError("missing matching plan")
    limit = 1 + 2 * plan.remaining
    # Game.position resets the clock. Use it only if even a completely
    # quiet line cannot reach the draw deadline in this proof.
    if v.quiet + limit >= 70:
        raise ValueError("too close to quiet deadline")
    own = opening(v)
    pre = [e[:4] + e[5:] for e in v.history]
    plans = {(): plan}
    leaves = Counter()
    replies = set()

    def visit(board, h):
        side = len(h) % 2
        game = Game.position(board, side)
        if game.is_terminal() or len(h) >= limit:
            raise ValueError("missing terminal")
        if side:
            actions = game.get_legal_actions()
            if len(h) == 1:
                replies.update(actions)
        else:
            if h not in plans:
                u = reconstruct(own, 0, pre[0][0], pre + list(h))
                plans[h] = finish.resume(u, plans[h[:-2]])
            actions = [plans[h].move]
        for move in actions:
            g = Game.position(board, side)
            line = h + (tuple(g.step(move)),)
            if not g.is_terminal():
                visit(g.get_global_state()[0], line)
            else:
                if g.get_rewards()[0] != 1:
                    raise ValueError("counterexample to the proof")
                leaves[len(line), g.result()[1]] += 1
                if paths is not None:
                    paths.add(line)

    count = 0
    for b in armies(v):
        visit(b, ())
        count += 1
    if not count or not leaves:
        raise ValueError("empty audit")
    return count, len(replies), len(plans), dict(sorted(leaves.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("views", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = bt.load(args.weights)
    for i, (v, old) in enumerate(cases(args.views)):
        plan = bt.start(v, old, weights)
        print(i, plan.move if plan else None, audit(v, plan), flush=True)
