"""Offline ablation. Play N fresh masked replies before a cheap terminal rollout."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search.mine_guard import Pending
from junqi.search.sampling import opening
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import archive204, field211
from scripts.fresh198 import games, player
from scripts.response211 import outcome

DEPTHS = (0, 1, 2, 4, 8)


def replies(sim, engine, depth, initial):
    # Reconstruct the occupied half in the current
    # mover's coordinates. No archived continuations or referee data are inputs.
    plans = list(initial)
    moves = []
    for t in range(depth):
        if sim.game.is_terminal():
            break
        v = sim.decision()
        events = [[*e[:4], *e[5:]] for e in v.history]
        first = events[0][0]
        own = [0] * 30 + opening(v)[30:]
        if reconstruct(own, 0, first, events) != v:
            raise ValueError("not a private decision")
        move, plans[t % 2] = engine.step(own, 0, first, events, plans[t % 2])
        moves.append(tuple(move))
        sim.move(move)
    return moves


def branches(board, v, event, engine, initial=(None, None)):
    def start():
        sim = Simulation(board, v.history)
        if sim.decision() != v:
            raise ValueError("different view")
        sim.move(tuple(event[1:3]))
        if sim.prefix[0] != tuple(event):
            raise ValueError("different combat")
        return sim

    moves = replies(start(), engine, max(DEPTHS), initial)
    for d in DEPTHS:
        sim = start()
        for action in moves[:d]:
            sim.move(action)
        yield sim


def recover(board, first, history, v, alt, engine):
    # Re-derive plans using only each side's own observations through the
    # reference decision. The opponent's response has yet to be selected.
    memory = [None, None]
    setups = [private_setup(board, seat) for seat in (0, 1)]
    if history[-1][0] or len(v.history) + 1 != len(history):
        raise ValueError("incorrect reference decision")
    for k, event in enumerate(history):
        side = event[0]
        move, memory[side] = engine.step(
            setups[side], side, first, history[:k], memory[side]
        )
        if tuple(event[1:3]) != tuple(move):
            raise ValueError("reference move changed")
    post, opponent = memory
    change = Pending(post, v, tuple(alt[1:3]), 2)
    return (opponent, post), deepcopy((opponent, change))


def aligned(sim, path, depth):
    return sim.prefix == tuple(map(tuple, path[: depth + 1]))


@torch.no_grad()
def report(source, path, plans=False):
    counts = {d: Counter() for d in DEPTHS}
    with path.open() as stream:
        for (key, b, f, h, y), row in zip(source, map(json.loads, stream), strict=True):
            if row["key"] != list(key) or row["base"] != y:
                raise ValueError("misaligned row")
            if "ply" not in row:
                if "prior" in row:
                    raise ValueError("missing ply")
                continue
            k = row["ply"] - 1
            alt = row["prior"]
            if games.ev.arena.result(b, f, h[:k] + alt["tail"]) != alt["score"]:
                raise ValueError("invalid score")
            v = next(v for t, v, _ in archive204.decisions(b, f, h) if t == k)
            # Preserve the same pair batch at every horizon.
            states = ((None, None), (None, None))
            if plans:
                states = recover(b, f, h[: k + 1], v, alt["tail"][0], player())
            old = branches(b, v, h[k], player(), states[0])
            new = branches(b, v, alt["tail"][0], player(), states[1])
            real = alt["score"] - y
            for d, left, right in zip(DEPTHS, old, new, strict=True):
                matched = aligned(left, h[k:], d) + aligned(right, alt["tail"], d)
                if plans and matched != 2:
                    raise ValueError("different continuation with plans")
                counts[d]["identical_lines"] += matched
                x, z = finish(player().actor, [left, right])
                outcome(counts[d], z - x, real)
                counts[d]["absolute_error_points"] += abs((z - x) - real)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--plans", action="store_true")
    a = p.parse_args()
    games.ev.web.setup()
    print(
        json.dumps(
            report(field211.source(a.source, a.dev), a.results, a.plans), sort_keys=True
        )
    )
