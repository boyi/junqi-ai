"""Retargeting regression. Never consult the original enemy to draw worlds."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models.strike import Model
from junqi.search import advance140, assignment, paired_reserve, strike
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged
from scripts.early_resolve import Start
from scripts.strike_report import trace

PLY = 30
EXPECTED = ((31, 33), (31, 30), (35, 30))


def players():
    base = games.ev.web.player
    weights = Model.load()
    return base, strike.Player(base, weights), assignment.Player(base, "relay", weights)


@torch.no_grad()
def prepare(path):
    g = list(games.stream(path))[176]
    if (g["group"], g["game"], g["first"]) != ("178", 177, 0):
        raise ValueError("wrong case")
    b, h = g["board"], g["events"][:PLY]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, 0, h)
    options = players()
    base = options[0]
    plans = (advance140.State(), strike.State(changed=True), strike.State(changed=True))
    choices = [p.step(own, 0, 0, h) for p in options]
    if choices != list(zip(EXPECTED, plans, strict=True)):
        raise ValueError("unexpected decision")
    actions = tuple(m for m, _ in choices)
    worlds = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=17901)
    if len({tuple(x) for x in [b, *worlds]}) != 13 or len(worlds) != 12:
        raise ValueError("expected 12 distinct substitutes")
    for index, board in enumerate([b, *worlds]):
        inputs = list(unchanged(v, board, 0, h))
        if len(inputs) != 2:
            raise ValueError("missing seat")
        for player, expected in zip(options, choices, strict=True):
            match.verify_choice(player, inputs, None, expected)
        yield index, board, h, actions


def run(job):
    index, b, h, actions = job
    answers = []
    for p, m in zip(players(), actions, strict=True):

        def pair(player=p, move=m):
            if not index:
                return player, games.ev.web.player
            return tuple(Start(games.ev.web.player, h, move) for _ in range(2))

        line, y, *_ = games.verified(b, 0, pair)
        if line[:PLY] != h or line[PLY][:3] != [0, *m]:
            raise ValueError("wrong line")
        detail = trace(b, 0, line, y, PLY, 35 if m[0] == 31 else 31)
        answers.append({"score": y, "tail": line[PLY:], "detail": detail})
    return {"index": index, "answers": answers}


def report(rows):
    if [r["index"] for r in rows] != list(range(13)):
        raise ValueError("incomplete panel")
    print(
        "reference",
        [(a["score"], a["tail"][:3], a["detail"]) for a in rows[0]["answers"]],
    )
    scores = [tuple(a["score"] for a in r["answers"]) for r in rows[1:]]
    print("substitutes", Counter(scores), list(map(sum, zip(*scores, strict=True))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.ev.web.setup()
    jobs = list(prepare(a.path))
    games.write(a.output, a.workers, run, jobs)
    with a.output.open() as data:
        report(list(map(json.loads, data)))
