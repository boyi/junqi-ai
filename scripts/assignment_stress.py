"""Substitute the full hidden army at both accepted fresh swap opportunities."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models.assignment import Model
from junqi.search import advance140, assignment, paired_reserve, strike
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged
from scripts.early_resolve import Start


@torch.no_grad()
def prepare(path, trial):
    """Select all accepted interventions without inspecting the outcome."""
    base = games.ev.web.player
    weights = Model.load()
    player = assignment.Player(base, "value", weights)
    with trial.open() as src:
        rows = iter(map(json.loads, src))
        for g in games.stream(path):
            if g["group"] != "179":
                raise ValueError("expected fresh games")
            for s in (0, 1):
                r = match.role(g, s)
                row = next(rows, None)
                if not row or row["key"] != ["179", g["game"], s, r["first"]]:
                    raise ValueError("wrong source")
                if "ply" not in row:
                    continue
                k = row["ply"]
                f, h = r["first"], r["events"][:k]
                own = private_setup(r["board"], 0)
                v = reconstruct(own, 0, f, h)
                old, post = base.step(own, 0, f, h)
                new, plan = player.step(own, 0, f, h)
                if old != tuple(r["events"][k][1:3]) or post != advance140.State():
                    raise ValueError("unexpected control")
                if old == new:
                    continue
                if new != tuple(row["suffix"][0][1:3]) or plan != strike.State(
                    changed=True
                ):
                    raise ValueError("unexpected intervention")
                worlds = paired_reserve.sample(
                    base.actor, base.base.nets, v, count=12, seed=17902
                )
                if len(worlds) != 12 or len({tuple(b) for b in worlds}) != 12:
                    raise ValueError("need twelve distinct substitute armies")
                for i, b in enumerate(worlds):
                    inputs = list(unchanged(v, b, f, h))
                    if len(inputs) != 2:
                        raise ValueError("missing seat")
                    match.verify_choice(base, inputs, None, (old, post))
                    match.verify_choice(player, inputs, None, (new, plan))
                    yield row["key"], i, b, f, h, (old, new)
        if next(rows, None) is not None:
            raise ValueError("extra records")


def run(job):
    key, i, b, f, h, actions = job
    scores = []
    for action in actions:

        def players(m=action):
            return tuple(Start(games.ev.web.player, h, m) for _ in range(2))

        line, score, *_ = games.verified(b, f, players)
        if line[: len(h)] != h or line[len(h)][:3] != [0, *action]:
            raise ValueError("wrong fork")
        scores.append(score)
    return {"key": key, "world": i, "scores": scores}


def report(rows):
    keys = [("179", 111, 0, 0), ("179", 180, 1, 0)]
    if [(tuple(r["key"]), r["world"]) for r in rows] != [
        (key, i) for key in keys for i in range(12)
    ]:
        raise ValueError("wrong panel")
    for key in keys:
        a = [tuple(r["scores"]) for r in rows if tuple(r["key"]) == key]
        print(key, Counter(a), list(map(sum, zip(*a, strict=True))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.ev.web.setup()
    jobs = list(prepare(a.path, a.trial))
    games.write(a.output, a.workers, run, jobs)
    with a.output.open() as data:
        report(list(map(json.loads, data)))
