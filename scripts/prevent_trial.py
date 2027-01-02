"""Replay the whole game after a possible change. Rotations are checks, not scores."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

from junqi.envs.game import private_setup, reconstruct
from junqi.search import pursuit_check
from scripts import mine_guard_rival, prevent_games, prevent_scan
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.replan_eval import summary


class Logged(pursuit_check.Player):
    def __init__(self, mode):
        super().__init__(prevent_games.incumbent(), games.ev.web.player, mode=mode)
        self.changes = []
        self.peak = 0

    def proposal(self, v, old):
        start = perf_counter()
        item = super().proposal(v, old)
        self.peak = max(self.peak, perf_counter() - start)
        if item:
            self.changes.append((len(v.history), item))
        return item


def verify(g, line, changes, mode):
    own = private_setup(g["board"], 0)
    f = g["first"]
    player = pursuit_check.Player(
        prevent_games.incumbent(), games.ev.web.player, mode=mode
    )
    for k, change in changes:
        h = line[:k]
        v = reconstruct(own, 0, f, h)
        if line[k][0] or tuple(line[k][1:3]) != change.new:
            raise ValueError("different move on the board")
        expected = player.step(own, 0, f, h)
        if expected[0] != change.new:
            raise ValueError("substitution failed to reproduce change")
        match.verify_choice(player, match.test_views(v, f, h), None, expected)


def run(g, *, mode):
    row = prevent_scan.screen(g, mode=mode)
    row["score"] = row["base"]
    row["mode"] = mode
    if "game" not in row:
        return row
    row.pop("game")
    b, f, h = g["board"], g["first"], g["events"]
    opponent = mine_guard_rival.Rival() if g["group"] == "182" else games.ev.web.player
    line, y, red, black = games.verified(b, f, lambda: (Logged(mode), opponent))
    changes = red[0].changes
    if changes != black[0].changes:
        raise ValueError("different interventions in opposite seat")
    if not changes:
        if line != h or y != g["score"]:
            raise ValueError("control differed before intervention")
        return row
    k, change = changes[0]
    if line[:k] != h[:k] or tuple(h[k][1:3]) != change.old or k < row["possible"]:
        raise ValueError("misaligned control")
    verify(g, line, changes, mode)
    row.update(
        score=y,
        changes=[dict(ply=t, **asdict(c)) for t, c in changes],
        suffix=line[k:],
        peak=round(max(red[0].peak, black[0].peak), 4),
    )
    return row


def report(rows):
    scores = [r["score"] for r in rows]
    base = [r["base"] for r in rows]
    print("games", len(rows), "changed", sum("changes" in r for r in rows))
    print("scores", sum(base), sum(scores), summary(scores, base, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--mode", choices=pursuit_check.MODES, default="double")
    args = p.parse_args()
    items = list(prevent_scan.source(args.control, args.previous))
    games.write(args.output, args.workers, partial(run, mode=args.mode), items)
    with args.output.open() as src:
        report(list(map(json.loads, src)))
