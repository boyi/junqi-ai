"""Whole-game costs and incremental results. All labels here are retrospective."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import pursuit
from junqi.search.clean_capture import conceded
from junqi.search.rescue import Defence
from scripts import cost_trial as trial
from scripts.reexposure_proof import rows
from scripts.replan_eval import summary


def exits(v, old):
    """A sufficient screen on friendly options only. A failed proof isn't a forced loss."""
    defence = Defence(v)
    guard = defence.guard
    if not conceded(guard, old):
        raise ValueError("not a known loss")
    quiet = [m for m in v.actions if not v.board[m[1]] and not conceded(guard, m)]
    allowed = [m for m in quiet if m in guard.allowed]
    safe = pursuit.screen(v, old, allowed) if allowed else set()
    return Counter(
        both_no_exit=int(not quiet),
        both_screened=int(bool(safe)),
        both_forced_loss=int(defence.check(v.actions, 3, False) == set(v.actions)),
    )


def grade(g, h):
    b, f = g["board"], g["first"]
    stats = Counter()
    for label, t, _, played in rows(b, f, h):
        if label in ("true", "ours", "theirs", "both"):
            stats[label] += 1
            stats[label + "_taken"] += played
            if label == "both" and played:
                v = reconstruct(private_setup(b, 0), 0, f, h[:t])
                stats.update(exits(v, tuple(h[t][1:3])))
    mem = Memory(private_setup(b, 0), 0, f)
    for t, e in enumerate(h):
        side, i, j, outcome = e[:4]
        if not side:
            stats["quiet"] += not outcome and t + 1 < len(h)
            rank = mem.board[i]
            stats["lost_attacking"] += outcome == 2 and 5 <= rank <= 9
            stats["raid"] += j < 30 and outcome in (1, 4)
            stats["flag"] += outcome == 4
        else:
            rank = mem.board[j]
            stats["lost_defending"] += outcome == 1 and 5 <= rank <= 9
        stats["senior_trade"] += outcome == 3 and 7 <= rank <= 9
        mem.push(e)
    return stats


def compare(paths, variants):
    totals = [Counter() for _ in range(len(variants) + 2)]
    scores = [[] for _ in totals]
    differences = [0] * len(totals)
    for aligned in zip(*(trial.read(p, paths) for p in variants), strict=True):
        g, _, _, h, y, _, _ = aligned[0]
        games = [(g["events"], g["score"]), (h, y)]
        for control, _, _, ref, score, path, z in aligned:
            if control != g or ref != h or score != y:
                raise ValueError("different controls")
            games.append((path, z))
        cache = {}
        for i, (path, score) in enumerate(games):
            if i and games[i - 1][0] != path:
                differences[i] += 1
            key = tuple(map(tuple, path))
            if key not in cache:
                cache[key] = grade(g, path)
            totals[i].update(cache[key])
            scores[i].append(score)
    for i, name in enumerate(["140", "163", *(p.name for p in variants)]):
        print(name, len(scores[i]), dict(totals[i]))
        if i:
            print(
                "different lines",
                differences[i],
                "vs previous",
                summary(scores[i], scores[i - 1], 8),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--variants", type=Path, nargs="+", required=True)
    args = p.parse_args()
    compare(args.paths, args.variants)
