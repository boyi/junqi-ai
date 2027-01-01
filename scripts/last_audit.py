"""Referee-only measurements. Never consult these labels while choosing a move."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import BASES, private_setup, reconstruct
from junqi.search import last_bomb as bomb
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import reexposure_match as match


def step(env, event):
    board = env.get_global_state()[0]
    if env.step(tuple(event[1:3])) != list(event):
        raise ValueError("different battle")
    return board


def depletion(b, first, h):
    """First trade involving our last non-HQ bomb. Capturing the flag is excluded."""
    env = Game(b, first)
    for t, event in enumerate(h):
        board = step(env, event)
        s, i, j, outcome = event[:4]
        if outcome != 3 or not bomb.last(board, j if s else i):
            continue
        target = i if s else j
        victim = -board[target]
        top = bomb.highest(board)
        after = env.get_global_state()[0]
        remaining = bomb.highest([-r for r in after])
        r = {
            "t": t,
            "passive": bool(s),
            "top": top,
            "victim": victim,
            "remaining": remaining,
            "unmatched": remaining > top,
            "commander": -9 in board,
        }
        if not s:
            v = reconstruct(private_setup(b, 0), 0, first, h[:t])
            g = Guard(v, Evidence(v.history))
            r.update(
                urgent=bool(g.danger or g.forced or g.probes or j in BASES),
                known=any(
                    x != target and x not in BASES and min(rs) > top and max(rs) <= 9
                    for x, rs in g.known.items()
                ),
                lo=min(g.known[target]),
                hi=max(g.known[target]),
            )
        return r


def attacks(b, first, h, t, top):
    """Hold the friendly threshold fixed at the fork for both arms."""
    env = Game(b, first)
    totals = Counter()
    for k, event in enumerate(h):
        before = step(env, event)
        s, x, j, outcome = event[:4]
        if k <= t or not s or not top < -before[x] <= 9 or outcome not in (1, 4):
            continue
        totals["captures"] += 1
        totals["flag"] += outcome == 4
        totals["early"] += k <= t + 8
        totals["early_officers"] += k <= t + 8 and 5 <= before[j] <= 8
    if not env.is_terminal():
        raise ValueError("unfinished")
    totals["breakthrough"] = int(bool(totals["captures"]))
    return totals


def classify(b, first, h, score):
    r = depletion(b, first, h)
    yield "all", Counter(games=1, points=score)
    if r is None:
        yield "unused", Counter(games=1, points=score)
        return
    total = attacks(b, first, h, r["t"], r["top"])
    total.update(
        games=1,
        points=score,
        unmatched=int(r["unmatched"]),
        stronger_target=int(r["top"] < r["victim"] <= 9),
        small=int(r["victim"] <= 4),
        marshal=int(r["victim"] == 9),
    )
    if r["passive"]:
        yield "passive", total
        return
    yield "active", total
    if r["urgent"]:
        return
    yield "optional", total
    if r["known"]:
        yield "known", total
    if r["top"] < 9 and r["commander"]:
        yield "marshal_gap", total
        if r["unmatched"]:
            yield "still_behind", total


def report(paths):
    totals = {}
    seen = set()
    for path in paths:
        for g, _ in match.source([path]):
            key = g["group"], g["game"], g["side"]
            if key in seen:
                raise ValueError("duplicate reference")
            seen.add(key)
            for name, c in classify(g["board"], g["first"], g["events"], g["score"]):
                totals.setdefault(name, Counter()).update(c)
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    report(p.parse_args().paths)
