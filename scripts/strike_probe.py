"""Diagnostic only. Inspect available contacts before the policy safety checks."""

import argparse
from collections import Counter
from itertools import groupby
from math import fsum
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.models import strike
from junqi.search import strike_elsewhere
from junqi.search.evidence import combat
from scripts import reexposure_games as games
from scripts import strike_rows

CUTS = (0.5, 0.65, 0.8)


def can_take(attackers, rank):
    """A win must leave the attacker alive, including an engineer clearing a mine."""
    return any(combat(r, rank) == 1 for r in attackers)


def scan(search, model, source):
    thresholds = {c: Counter() for c in CUTS}
    totals = Counter()
    for game in source:
        b, f, h = game["board"], game["first"], game["events"]
        data = strike_rows.scan(game)
        for (s, k), contacts in groupby(
            data["rows"], key=lambda r: (r["side"], r["ply"])
        ):
            rows = list(contacts)
            target = next(r for r in rows if r["move"][1] == r["j"])
            old = target["move"]
            totals["bomb"] += 1
            totals["low"] += target["rank"] <= 6
            board, first, line = games.orient(b, f, h, s)
            v = reconstruct(private_setup(board, 0), 0, first, line[:k])
            same = [v.board[x] for x, y in v.actions if y == old[1] and v.board[x] < 10]
            totals["same"] += bool(same)
            totals["wins"] += can_take(same, target["rank"])
            totals["another"] += len(rows) > 1
            if fsum(model.predict((target["x"], target["p"]))[:6]) < 0.75:
                continue
            totals["likely"] += 1
            options = strike_elsewhere.assess(search, v, old)
            if not options:
                continue
            score, _, _, x, y = options[0]
            ref = Game(board, first)
            for e in line[:k]:
                if ref.step(tuple(e[1:3])) != e:
                    raise ValueError("invalid history")
            other = -ref.get_global_state()[0][y]
            for cut, stats in thresholds.items():
                if score >= cut:
                    stats["n"] += 1
                    stats["weak"] += target["rank"] <= 6
                    stats["wins"] += combat(v.board[x], other) == 1
    return totals, thresholds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    games.ev.web.setup()
    print(
        scan(
            games.ev.web.player.actor.search,
            strike.Model.load(),
            strike_rows.source(args.paths, "train"),
        )
    )
