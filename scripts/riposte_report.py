"""Measure matched policy scores and officer survival. Report every changed role."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from junqi._engine import Game

from junqi.envs.game import CAMPS
from junqi.search.front_cover import FRONT, THRESHOLD
from scripts import cost_trial, handoff_trial, riposte_audit
from scripts import reexposure_games as games
from scripts.replan_eval import summary


def stats(b, f, h, t, m):
    """The referee follows the same physical officer, even after a second move."""
    env = Game(b, f)
    origin, target = m
    officer = origin
    same = True
    counts = Counter()
    for k, event in enumerate(h):
        s, x, j, kind = event[:4]
        if k >= t and k < t + 12:
            board = env.get_global_state()[0]
            if k == t:
                if not 7 <= board[origin] <= 9:
                    raise ValueError("different officer")
                counts["commander"] = int(board[origin] == 9)
            if kind in (2, 3):
                counts[("them" if s else "us") + "_senior"] += int(
                    7 <= abs(board[x]) <= 9
                )
                counts[("them" if s else "us") + "_bomb"] += int(abs(board[x]) == 10)
            if kind in (1, 3, 4):
                counts[("us" if s else "them") + "_senior"] += int(
                    7 <= abs(board[j]) <= 9
                )
                counts[("us" if s else "them") + "_bomb"] += int(abs(board[j]) == 10)
            if not s and x == officer:
                if same and j == target:
                    counts["strike"] = 1
                    exchange = riposte_audit.labels(board, h, k)
                    counts["strike_same"] = int(exchange["same"])
                    counts["strike_bad"] = int(exchange["bad"])
                if k > t and j == origin and kind in (0, 1):
                    counts["return"] = 1
                officer = j if kind in (0, 1, 4) else None
            if s and j == officer and kind in (1, 3):
                officer = None
            if (s and x == target) or (not s and j == target and kind != 2):
                same = False
            for depth in (2, 6, 12):
                if k - t < depth:
                    counts[f"alive{depth}"] = int(officer is not None)
        if env.step((x, j)) != event:
            raise ValueError("incorrect outcome")
    if not env.is_terminal():
        raise ValueError("partial match")
    for side, team in enumerate(("us", "them")):
        counts[team + "_flag"] = int(h[-1][3] == 4 and h[-1][0] == side)
    return counts


def compare(g, r):
    if any(g[k] != r[k] for k in cost_trial.KEYS):
        raise ValueError("different role")
    h, b, f = g["events"], g["board"], g["first"]
    if not r.get("edits"):
        cost_trial.line(g, r)
        return g["score"], None
    ((t, old, new),) = r["edits"]
    if (
        not 0 <= t < len(h)
        or h[t][0] != 0
        or tuple(old) not in FRONT
        or h[t][1:3] != old
        or new[0] != old[0]
        or new[1] not in CAMPS
        or not THRESHOLD <= r["risk"] <= 1
        or not r["suffix"]
        or r["suffix"][0][:4] != [0, *new, 0]
    ):
        raise ValueError("inconsistent edit")
    alt = h[:t] + r["suffix"]
    score = games.ev.arena.result(b, f, alt)
    if score != r["score"]:
        raise ValueError("incorrect result")
    env = Game(b, f)
    for e in h[:t]:
        env.step(tuple(e[1:3]))
    z = riposte_audit.labels(env.get_global_state()[0], h, t)
    return score, {
        "key": [g[k] for k in cost_trial.KEYS],
        "t": t,
        "old": old,
        "new": new,
        "risk": r["risk"],
        "seconds": r["seconds"],
        "base": g["score"],
        "score": score,
        "actual": z,
        "original": stats(b, f, h, t, old),
        "retreat": stats(b, f, alt, t, old),
    }


def report(data):
    points = []
    base = []
    blocked = 0
    forks = []
    for g, r in data:
        score, info = compare(g, r)
        points.append(score)
        base.append(g["score"])
        blocked += int(bool(r.get("blocked")))
        if info:
            forks.append(info)
    result = {
        "roles": len(base),
        "blocked": blocked,
        "changes": len(forks),
        "base": Counter(base),
        "scores": Counter(points),
        "total": sum(points),
        "effect": summary(points, base, 8),
        "forks": forks,
        "expected": sum(r["risk"] for r in forks),
        "median_cpu": median(r["seconds"] for r in forks) if forks else None,
    }
    for name in ("actual", "original", "retreat"):
        counts = Counter()
        for r in forks:
            counts.update(r[name])
        result[name] = counts
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    a = p.parse_args()
    with a.trial.open() as f:
        pairs = zip(handoff_trial.source(a.paths), map(json.loads, f), strict=True)
        print(json.dumps(report(pairs), allow_nan=False))
