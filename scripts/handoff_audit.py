"""Count attacks and openings before the action filter, from the frozen references."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import BASES, Memory, private_setup
from junqi.search import handoff
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import handoff_trial


def kind(v, m):
    g = Guard(v, Evidence(v.history))
    if g.probes or g.forced or g.danger:
        return "urgent"
    if not handoff.lanes(v, m):
        return "none"
    _, j = m
    if j >= 30:
        return "home"
    return "moved" if v.moved[j] else "stationary"


def counts(g):
    board, first = g["board"], g["first"]
    env = Game(board, first)
    mem = Memory(private_setup(board, 0), 0, first)
    totals = Counter()
    for e in g["events"]:
        s, i, j = e[:3]
        if not s and mem.board[i] == 10 and mem.board[j] == -13 and j not in BASES:
            v = mem.decision()
            k = kind(v, (i, j))
            direct = handoff.shots(v.board, v.actions, j)
            totals["attacks"] += 1
            totals[k] += 1
            if k != "urgent":
                totals["direct"] += bool(direct)
            if k == "stationary":
                totals["also_direct"] += bool(direct)
                victim = -env.get_global_state()[0][j]
                totals["small"] += victim <= 4
                totals["senior"] += victim in (8, 9)
        if env.step(tuple(e[1:3])) != e:
            raise ValueError("different battle")
        mem.push(e)
    totals["roles"] = 1
    totals["with_stationary"] = int(bool(totals["stationary"]))
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    total = Counter()
    for g in handoff_trial.source(p.parse_args().paths):
        total.update(counts(g))
    print(json.dumps(total, sort_keys=True))
