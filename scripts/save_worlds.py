"""Paired finishes under different hidden layouts from fixed public histories."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.envs.game import reconstruct, rotate
from junqi.search import save_bomb
from scripts import mine_guard_rival, route_variants, save_trial
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged


class Prefix:
    """Replay only the fixed public prefix. Start both policies without plans."""

    def __init__(self, player, line, role):
        self.player = player
        self.line = line
        self.role = role

    def step(self, own, seat, first, events, state):
        if len(events) < len(self.line):
            event = self.line[len(events)]
            if event[0] != self.role:
                raise ValueError("wrong side to move")
            return rotate(event[1:3], seat ^ self.role), None
        return self.player.step(own, seat, first, events, state)


def jobs(cases, count, *, reply_only=False):
    groups = ("170", "184b") if reply_only else ("182", "184b")
    seed = 18503 if reply_only else 18501
    for case in cases:
        group = case["group"]
        if group not in groups:
            continue
        f, h = case["first"], case["history"]
        v = reconstruct(case["own"], 0, f, h)
        boards = list(route_variants.draws(v, count, seed))
        if len(set(map(tuple, boards))) != count:
            raise ValueError("repeated layout")
        for j, b in enumerate(boards):
            # Check public outcomes and observations under both rotations.
            list(unchanged(v, b, f, h))
            yield case, j, b


def play(job, *, reply_only=False):
    case, j, b = job
    group, f, h = case["group"], case["first"], case["history"]
    row = {"group": group, "game": case["game"], "draw": j}
    for label in ("old", "new"):

        def make(label=label):
            player = save_trial.incumbent()
            if label == "new":
                player = save_bomb.Player(player, reply_only=reply_only)
            rival = mine_guard_rival.Rival() if group == "182" else games.ev.web.player
            return Prefix(player, h, 0), Prefix(rival, h, 1)

        line, y, *_ = games.verified(b, f, make)
        k = len(h)
        if line[:k] != h or line[k][1:3] != case[label]:
            raise ValueError("different prefix or masked choice")
        row[label] = y
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--reply-only", action="store_true")
    args = p.parse_args()
    data = Path(__file__).resolve().parents[1] / "tests/save_bomb_cases.json"
    schedule = list(
        jobs(json.loads(data.read_text()), args.count, reply_only=args.reply_only)
    )
    expected = (3 if args.reply_only else 2) * args.count
    if not schedule or len(schedule) != expected:
        p.error("expected complete positions and positive draw count")
    games.write(
        args.output, args.workers, partial(play, reply_only=args.reply_only), schedule
    )
    with args.output.open() as stream:
        rows = list(map(json.loads, stream))
    for group, game in sorted({(x["group"], x["game"]) for x in rows}):
        pairs = [
            (x["old"], x["new"])
            for x in rows
            if (x["group"], x["game"]) == (group, game)
        ]
        print(group, game, "points", *(sum(col) for col in zip(*pairs)))
        print(
            "gains",
            sum(y > x for x, y in pairs),
            "losses",
            sum(y < x for x, y in pairs),
        )
