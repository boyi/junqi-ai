"""Replay the field as played. Rerun every possible intervention twice from deployment."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.search import early
from junqi.search import rail_retreat as policy
from scripts import (
    cost_trial,
    early_fit,
    early_predict,
    early_report,
    rail_case,
    reflection_reserve,
)
from scripts import reexposure_games as games
from scripts.replan_eval import summary


def forks(own, f, h):
    mem = Memory(own, 0, f)
    for k, e in enumerate(h[: policy.LIMIT]):
        s, i, j, *_ = e
        # Ignore plans here to include every possible first change.
        if (
            not s
            and mem.board[i] == 10
            and mem.board[j] == -13
            and policy.alternative(mem.decision(), (i, j))
        ):
            yield k
        mem.push(e)


def held(group, model, paths):
    control, trial, predictions = paths
    models, _ = early_predict.assets(model)
    if models[0].steps != early_fit.LATER:
        raise ValueError("need the long forecast")
    with trial.open() as t, predictions.open() as p:
        for g, r, q in zip(
            early_report.roles(control),
            map(json.loads, t),
            map(json.loads, p),
            strict=True,
        ):
            if g["group"] != group:
                raise ValueError("wrong cohort")
            row = early_report.audit(models, g, r, q, set())
            moves = row.get("moves", {})
            line = r["line"] if moves.get("both") != moves.get("base") else g["events"]
            yield g, None
            yield dict(g, events=line, score=row["scores"]["both"]), model


def schedule(a):
    for g in early_fit.records(a.archive):
        yield g, None
    yield from held("172", a.model, a.held)
    yield from held("173", a.model, a.fresh)


@torch.no_grad()
def run(job):
    g, model = job
    b, f, h = g["board"], g["first"], g["events"]
    key = [g[k] for k in cost_trial.KEYS]
    out = {
        "key": key,
        "long": model is not None,
        "base": g["score"],
        "score": g["score"],
    }
    own = private_setup(b, 0)
    candidates = list(forks(own, f, h))
    if not candidates:
        return out
    base = games.ev.web.player
    opponent = base
    if model:
        base = early.Player(base, *early_predict.assets(model))
    player = policy.Player(base)
    line, y, *_ = games.verified(b, f, lambda: (player, opponent))
    changes = reflection_reserve.audit(player, own, f, line)
    if not changes:
        if line != h or y != g["score"]:
            raise ValueError("unreported change")
        return out
    k, old, _ = changes[0]
    if k not in candidates or line[:k] != h[:k] or tuple(h[k][1:3]) != old:
        raise ValueError("different fork")
    return dict(
        out,
        changes=changes,
        score=y,
        old=rail_case.trace(b, f, h, k, old[0]),
        new=rail_case.trace(b, f, line, k, old[0]),
    )


def report(rows):
    for group, long in [
        ("archive", False),
        ("172", False),
        ("172", True),
        ("173", False),
        ("173", True),
    ]:
        part = [
            r
            for r in rows
            if r["long"] == long
            and (
                r["key"][0] in early_fit.COHORTS
                if group == "archive"
                else r["key"][0] == group
            )
        ]
        if len(part) != (4608 if group == "archive" else 512):
            raise ValueError("wrong schedule size")
        active = [r for r in part if "changes" in r]
        print(
            group, long, len(part), len(active), sum(len(r["changes"]) for r in active)
        )
        scores = [r["score"] for r in part]
        print(Counter(scores), summary(scores, [r["base"] for r in part], 8))
        for name in ("old", "new"):
            print(
                name, rail_case.metrics((r[name], r["changes"][0][0]) for r in active)
            )
        for r in active:
            print(r["key"], r["changes"], r["base"], r["score"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("archive", type=Path, nargs=9)
    p.add_argument("held", type=Path, nargs=3)
    p.add_argument("fresh", type=Path, nargs=3)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    games.write(args.output, args.workers, run, schedule(args))
    with args.output.open() as stream:
        report(list(map(json.loads, stream)))
