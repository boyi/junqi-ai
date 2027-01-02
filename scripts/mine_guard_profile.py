"""Measure what the last move revealed, then label from the referee for analysis."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.search import mine_guard as mg
from junqi.search.evidence import ORIGINS, Evidence
from scripts import mine_guard_trial as trial
from scripts.replan_eval import summary
from scripts.return_eval import SCHEDULE


def key(g):
    return [g[k] for k in ("group", "game", "side", "first")]


@torch.no_grad()
def profile(g):
    """First tactical opportunity on a 140 trajectory, ignoring pending state."""
    b, f = g["board"], g["first"]
    mem = Memory(private_setup(b, 0), 0, f)
    for i, e in enumerate(g["events"]):
        old = tuple(e[1:3])
        if (
            i
            and not e[0]
            and not e[3]
            and mg.exposed(mem.board, old, mem.quiet, g["events"][i - 1][2])
        ):
            v = mem.decision()
            d = mg.alarm(v, old, all_arrivals=True)
            if d and mg.options(v, old, all_arrivals=True):
                _, start, dest, _, captured, *_ = v.history[-1]
                gate = v.board.index(12) - 5
                before = list(v.board)
                before[start], before[dest] = -13, captured
                earlier = mg.rail_alarm.reaches(before, start, gate)
                current = mg.rail_alarm.reaches(v.board, dest, gate)
                # Compare with the original neural rank estimate, masked to
                # compatible ranks. Neither score nor label drives a move.
                evidence = Evidence(v.history)
                token = evidence.at[dest]
                net = trial.games.ev.web.player.actor.search
                weights = net.distribution(evidence, v.history).tolist()[
                    ORIGINS.index(token)
                ]
                estimate = weights[0] / sum(weights[r - 1] for r in d.guard.known[dest])
                return {
                    "key": key(g),
                    "ply": i,
                    "earlier": earlier,
                    "current": current,
                    "estimate": estimate,
                    "engineer": b[token] == -1,
                }
        mem.push(e)
    return {"key": key(g)}


def keys(split):
    for group in trial.BATCHES[split]:
        for n in range(4 * SCHEDULE[group][1]):
            for side in (0, 1):
                yield [group, n + 1, side, (n % 2) ^ side]


def read(path, split):
    with path.open() as f:
        data = list(map(json.loads, f))
    if [r["key"] for r in data] != list(keys(split)):
        raise ValueError("incomplete or misaligned formation groups")
    return data


def report(rows):
    hits = [r for r in rows if "ply" in r]
    print(
        "earlier, current, engineer",
        Counter((r["earlier"], r["current"], r["engineer"]) for r in hits),
    )
    print(
        "estimate under 5%, engineer",
        Counter((r["estimate"] < 0.05, r["engineer"]) for r in hits),
    )


def compare(wide, narrow):
    for a, b in zip(wide, narrow, strict=True):
        if any(a[k] != b[k] for k in ("key", "ref", "base")) or (
            "ply" in b and ("ply" not in a or b["ply"] < a["ply"])
        ):
            raise ValueError("different control or earlier filtered intervention")
    for rows in (wide, narrow):
        trial.report(rows)
        print(summary([r["score"] for r in rows], [r["base"] for r in rows], 8))
    print(
        "narrow vs wide",
        summary([r["score"] for r in narrow], [r["score"] for r in wide], 8),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=trial.BATCHES)
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="*", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--compare", nargs=2, type=Path, metavar=("ALL_ARRIVALS", "NEW_ROUTE")
    )
    a = p.parse_args()
    if a.paths:
        trial.games.write(a.output, a.workers, profile, trial.roles(a.paths, a.split))
    report(read(a.output, a.split))
    if a.compare:
        compare(*(read(path, a.split) for path in a.compare))
