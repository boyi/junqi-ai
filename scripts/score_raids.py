"""Retrospective calibration of forced-raid estimates on fixed observations."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from zlib import crc32

import torch

from junqi._engine import Game, raids
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.sampling import Sampler
from junqi.search.strata import intruder, risk, strata
from junqi.training.storage import records


def estimate(search, v):
    """Evaluate all guard-allowed alternatives without the referee state."""
    e = Evidence(v.history)
    g = Guard(v, e)
    if g.danger or g.forced or len(g.allowed) < 2:
        return
    pred = search.distribution(e, v.history).tolist()
    rows = dict(zip(ORIGINS, pred, strict=True))
    cells = {x: rows[t] for x, t in e.at.items()}
    sampler = Sampler(e, pred)
    extra = strata(v, e, g.known, cells, sampler)
    if not extra:
        return
    rng = Random(crc32(str((v.board, v.history)).encode()))
    guesses = [sampler.draw(rng) for _ in range(4 + len(extra))]
    actions = sorted(g.allowed)
    base = risk(v, e, [(draw, 0.25) for draw in guesses[:4]], actions)
    wide = risk(v, e, [(draw, 1 / len(guesses)) for draw in guesses], actions)
    grid = risk(v, e, extra, actions)
    combined = {a: (base[a] + 2 * grid[a]) / 3 for a in actions}
    return actions, dict(base=base, wide=wide, combined=combined), len(guesses)


def measure(totals, report, labels, played):
    actions, estimates, budget = report
    totals["positions"] += 1
    totals["worlds"] += budget
    for action, y in zip(actions, labels, strict=True):
        for group in ("all", "played") if action == played else ("all",):
            totals[group] += 1
            totals[group + "_positive"] += y
            for key, predictions in estimates.items():
                prob = predictions[action]
                name = group + "_" + key
                totals[name + "_sse"] += (prob - y) ** 2
                totals[name + "_miss"] += y and prob == 0
                totals[name + "_false"] += not y and prob > 0
                # Compare alarms also at one hit per four original draws.
                totals[name + "_miss25"] += y and prob < 0.25
                totals[name + "_false25"] += not y and prob >= 0.25


def audit(search, rec, player, totals):
    replay(rec)
    p = rec["players"].index(player)
    memory = Memory(private_setup(rec["initial"], p), p, rec["first"])
    game = Game(rec["initial"], rec["first"])
    for event in rec["events"]:
        if event[0] == p:
            v = memory.decision()
            enemies = {x for x, r in enumerate(v.board) if r < 0}
            report = estimate(search, v) if intruder(v, enemies) is not None else None
            if report is not None:
                # The truth and the recorded action enter only after prediction.
                actual = game.get_global_state()[0]
                if p:
                    actual = [-r for r in actual[::-1]]
                labels = raids(actual, v.quiet, report[0])
                measure(totals, report, labels, rotate(event[1:3], p))
        memory.push(event)
        game.step(tuple(event[1:3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--player", choices=("a", "b"), default="a")
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    search = load_actor(args.model).search
    if search.joint is not None:
        parser.error("expected a model without a joint layout prior")
    totals = Counter()
    for path in args.files:
        for rec in records(path):
            audit(search, rec, args.player, totals)
    for group in ("all", "played"):
        if totals[group]:
            for key in ("base", "wide", "combined"):
                name = group + "_" + key
                totals[name + "_brier"] = totals[name + "_sse"] / totals[group]
    print(json.dumps(totals, indent=2))
