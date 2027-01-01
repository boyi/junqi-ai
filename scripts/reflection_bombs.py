"""Separate actual low trades from publicly identifiable ones on the played prefix."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import Memory, private_setup
from junqi.search.bomb_budget import before
from scripts import reexposure_games as games
from scripts import reflection_report as audit


def scan(search, b, f, h):
    """Only the referee reads the true rank, after computing the masked estimate."""
    mem = Memory(private_setup(b, 0), 0, f)
    game = Game(b, f)
    results = []
    for k, event in enumerate(h):
        s, i, j, c, *_ = event
        if not s and c == 3 and mem.board[i] == 10:
            options, prob = before(search, mem.decision(), (i, j))
            actual = -game.get_global_state()[0][j]
            if actual not in options:
                raise ValueError("incompatible referee label")
            results.append(
                {
                    "ply": k + 1,
                    "move": (i, j),
                    "support": options,
                    "p": prob,
                    "actual": actual,
                }
            )
        if game.step((i, j)) != event:
            raise ValueError("wrong replay")
        mem.push(event)
    return results


def details(cases):
    result = Counter()
    for label, ys in cases:
        result["roles"] += 1
        early = 0
        for y in ys:
            result["attacks"] += 1
            low = y["actual"] <= 6
            result["low"] += low
            result["certain"] += max(y["support"]) <= 6
            if y["p"] >= 0.75:
                result["predicted"] += 1
                result["predicted_low"] += low
            if y["ply"] <= 8:
                result["first_eight"] += 1
                result["first_eight_low"] += low
                early += low
        if early == 2:
            result["both"] += 1
            result["both_score"] += label
    return dict(result)


def run(control, trial):
    search = games.ev.web.player.actor.search
    known = audit.past()
    groups = {k: [] for k in ("all", *audit.MODES)}
    with trial.open() as stream:
        for g, r in zip(audit.source(control), map(json.loads, stream), strict=True):
            row = audit.audit(g, r, known)
            b, f, h = g["board"], g["first"], g["events"]
            old = scan(search, b, f, h)
            groups["all"].append((g["score"], old))
            if "moves" not in row:
                continue
            new = scan(search, b, f, r["line"])
            for mode, move in row["moves"].items():
                records = old if move == row["moves"]["base"] else new
                groups[mode].append((row["scores"][mode], records))
            print(
                json.dumps(
                    {"key": row["key"], "base": old, "other": new},
                    separators=(",", ":"),
                )
            )
    for name, entries in groups.items():
        print(name, details(entries))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("trial", type=Path)
    a = p.parse_args()
    games.ev.web.setup()
    run(a.control, a.trial)
