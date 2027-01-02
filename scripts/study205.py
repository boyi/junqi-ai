"""Matched continuations of public late-game prefixes. The arbiter owns the army."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.models.flag_signal import draws
from junqi.search import tempo205 as policy
from scripts import fresh202, fresh204
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix

FIXTURE = Path(__file__).resolve().parents[1] / "tests/return205.json"
MODES = ("base", "once", "hold", "pair", "vacant")


def case():
    _, army, first = list(fresh202.openings(fresh204.SEED))[60]
    army, first, _ = games.orient(army, first, [], 1)
    history = json.loads(FIXTURE.read_text())
    return army, first, history


def view(army, first, h):
    return reconstruct(private_setup(army, 0), 0, first, h)


def position(army, first, prefix):
    """Referee only. Prevent repeats that change just the captured inventory."""
    game = Game(army, first)
    for event in prefix:
        if game.step(tuple(event[1:3])) != event:
            raise ValueError("different prefix")
    return tuple(game.get_global_state()[0])


def schedule():
    b, f, h = case()
    prefix = h[:125]
    v = view(b, f, prefix)
    seen = {tuple(b)}
    boards = {position(b, f, prefix)}
    yield ("original", 0), b, f, prefix
    for name, n, seed in (("discovery", 12, 31204126), ("additional", 32, 4503205)):
        for idx, army in enumerate(draws(v, n, seed), 1):
            if tuple(army) in seen:
                raise ValueError("repeated army")
            seen.add(tuple(army))
            boards.add(position(army, f, prefix))
            yield (name, idx), army, f, prefix

    # Fresh check after studying the other branches. Exclude duplicate live positions.
    idx = 0
    for army in draws(v, 128, 4504205):
        live = position(army, f, prefix)
        if live in boards:
            continue
        boards.add(live)
        idx += 1
        yield ("check", idx), army, f, prefix
        if idx == 24:
            return
    raise ValueError("insufficient distinct live positions")


def run(job, modes=MODES):
    key, b, f, prefix = job
    v = view(b, f, prefix)
    if len(list(unchanged(v, b, f, prefix))) != 2:
        raise ValueError("missing seat")
    result = {}
    for mode in modes:

        def make(mode=mode):
            bot = player() if mode == "base" else policy.Player(player(), mode)
            return Prefix(bot, prefix, 0), Prefix(player(), prefix, 1)

        line, y, *_ = games.verified(b, f, make)
        tail = line[len(prefix) :]
        expected = [7, 11] if mode == "base" else [5, 30]
        if line[: len(prefix)] != prefix or tail[0][1:3] != expected:
            raise ValueError("different public decision")
        result[mode] = {"score": y, "ending": ending(b, f, line), "tail": tail}
    return {"key": key, "results": result}


def report(path):
    totals = {}
    for job, row in zip(
        schedule(), map(json.loads, path.read_text().splitlines()), strict=True
    ):
        (name, idx), b, f, h = job
        if [name, idx] != row["key"]:
            raise ValueError("wrong order")
        counts = totals.setdefault(name, {m: Counter() for m in MODES})
        for m in MODES:
            r = row["results"][m]
            line = h + r["tail"]
            if (
                games.ev.arena.result(b, f, line) != r["score"]
                or ending(b, f, line) != r["ending"]
            ):
                raise ValueError("wrong result")
            counts[m][r["score"]] += 1
        if any(row["results"][k] != row["results"]["pair"] for k in ("hold", "vacant")):
            print(name, idx, "changed", [row["results"][m]["score"] for m in MODES])
    for name, counts in totals.items():
        print(name, counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    games.write(args.out, args.workers, run, list(schedule()))
    report(args.out)
