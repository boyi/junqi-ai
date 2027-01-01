"""Adjudicate exchanges only after the player's masked prediction has been made."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import BASES, Memory, private_setup
from scripts import handoff_trial


def attacks(g):
    mem = Memory(private_setup(g["board"], 0), 0, g["first"])
    for t, event in enumerate(g["events"]):
        s, i, j = event[:3]
        if not s and 7 <= mem.board[i] <= 9 and mem.board[j] == -13 and j not in BASES:
            yield t, mem.decision(), (i, j)
        mem.push(event)


def labels(board, h, t):
    """board is the pre-contact truth for the referee only."""
    _, _, j, c = h[t][:4]
    b = -board[j]
    r = h[t + 1] if len(h) > t + 1 else None
    taken = bool(r and r[3] in (1, 3))
    same = taken and c == 1 and r[2] == j
    away = taken and r[2] != j and 7 <= board[r[2]] <= 9
    prev = bool(t and r and r[1] == h[t - 1][2] and h[t - 1][3] in (0, 1))
    pay = bool(
        c == 1
        and t + 2 < len(h)
        and (same or away)
        and r[3] == 1
        and h[t + 2][2] == r[2]
        and h[t + 2][3] in (1, 3)
    )
    return {
        "won": c == 1,
        "held": c == 1 and not same,
        "same": same,
        "other": away and c == 1,
        "last": prev and same,
        "bomb": same and board[r[1]] == -10,
        "small": c == 1 and b <= 4,
        "bad": same and b <= 4 and not pay,
        "paid": pay,
        "dead": c in (2, 3) or same,
    }


def report(g):
    game = Game(g["board"], g["first"])
    h = g["events"]
    k = 0
    counts = Counter()
    for t, v, m in attacks(g):
        while k < t:
            if game.step(tuple(h[k][1:3])) != h[k]:
                raise ValueError("different prefix")
            k += 1
        b = game.get_global_state()[0]
        z = labels(b, h, t)
        counts.update(z)
        counts["total"] += 1
        if z["same"]:
            counts["lost_" + str(b[m[0]])] += 1
        if z["bad"]:
            counts["bad_last"] += z["last"]
            counts["bad_bomb"] += z["bomb"]
            counts["bad_moved"] += v.moved[m[1]]
            counts["bad_score"] += g["score"]
            counts["bad_same_target"] += any(
                1 <= v.board[i] < b[m[0]] and j == m[1] for i, j in v.actions
            )
    counts["roles"] = 1
    counts["bad_roles"] = int(bool(counts["bad"]))
    counts["same_roles"] = int(bool(counts["same"]))
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    counts = Counter()
    for g in handoff_trial.source(p.parse_args().paths):
        counts.update(report(g))
    print(json.dumps(counts, sort_keys=True))
