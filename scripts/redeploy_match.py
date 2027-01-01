"""Join scored continuations only after building the common masked menu."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models import redeploy
from junqi.search import front_cover, regroup
from scripts import cost_trial, regroup_trial, riposte_report
from scripts import reexposure_games as games


def jobs(paths, trials, camp, develop):
    with camp.open() as a, develop.open() as b:
        for (g, r), c, d in zip(
            regroup_trial.jobs(paths, trials),
            map(json.loads, a),
            map(json.loads, b),
            strict=True,
        ):
            for row in (c, d):
                if (
                    any(g[k] != row[k] for k in cost_trial.KEYS)
                    or row["base"] != g["score"]
                ):
                    raise ValueError("mismatched arm")
            yield g, r, c, d


def score(g, h, y):
    if games.ev.arena.result(g["board"], g["first"], h) != y:
        raise ValueError("incorrect trajectory score")


def trajectory(g, r, expected):
    t = r["t"]
    path = g["events"][:t] + r["suffix"]
    if path[t][:4] != [0, *expected, 0] or tuple(r["move"]) != expected:
        raise ValueError("incorrect first action")
    score(g, path, r["once"])
    if "second" in r:
        k = r["retry"]
        if (
            not t < k < min(len(path), t + regroup.WINDOW)
            or not r["rest"]
            or r["rest"][0][:4] != [0, *r["second"], 0]
        ):
            raise ValueError("invalid retry")
        if regroup.track(*r["original"], path[t:k]) != tuple(path[k][1:3]):
            raise ValueError("different officer or target")
        path = path[:k] + r["rest"]
    score(g, path, r["follow"])
    return path


def check_arms(g, r, c, d, item, options):
    labels = {"base": g["score"]}
    paths = {"base": g["events"]}
    for label, row in (("camp", c), ("develop", d)):
        if (
            row["t"] != item["t"]
            or row["original"] != item["old"]
            or row["camp"] != item["score"]
        ):
            raise ValueError("different prefix or score")
        if label not in options:
            if (
                "move" in row
                or row["once"] != g["score"]
                or row["follow"] != g["score"]
            ):
                raise ValueError("unexpected development")
            continue
        if label == "camp" and (
            row["suffix"] != r["suffix"] or row["once"] != r["score"]
        ):
            raise ValueError("different camp control")
        paths[label] = trajectory(g, row, options[label])
        labels[label] = row["follow"]
    return labels, paths


@torch.no_grad()
def run(job, *, risk, model=None):
    g, r, c, d = job
    camp, item = riposte_report.compare(g, r)
    key = [g[k] for k in cost_trial.KEYS]
    out = {"key": key, "base": g["score"]}
    if not item:
        for x in (c, d):
            if (
                "t" in x
                or x["follow"] != camp
                or x["once"] != camp
                or x["camp"] != camp
            ):
                raise ValueError("unscheduled intervention")
        return out
    base = games.ev.web.player
    t = item["t"]
    prefix = g["events"][:t]
    f = g["first"]
    own = private_setup(g["board"], 0)
    v = reconstruct(own, 0, f, prefix)
    q = front_cover.offer(base, risk, v, tuple(item["old"]))
    if not q or q.camp != tuple(item["new"]):
        raise ValueError("different proposal")
    options, rows = redeploy.menu(base, v, q)
    if model is not None:
        pick = redeploy.select(model, rows)
        m = options[pick]
        watch = None if pick == "base" else regroup.Watch(v, q.attack, m)

        def make():
            return redeploy.Player(base, risk, model)

        regroup_trial.verify(
            make(), v, f, prefix, None, (m, regroup.State(decided=True, watch=watch))
        )
        # Run from the opening, even when the learned policy keeps the original.
        path, y = regroup_trial.replay(g, make, prefix, m)
        out.update(pick=pick, score=y)
    labels, paths = check_arms(g, r, c, d, item, options)
    if model is not None and (path != paths[pick] or y != labels[pick]):
        raise ValueError("different live result")
    return dict(out, t=t, x=rows, y=labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("camp", type=Path)
    p.add_argument("develop", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--model", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    risk = json.loads(a.policy.read_text())["full"]
    model = json.loads(a.model.read_text()) if a.model else None
    games.write(
        a.output,
        a.workers,
        partial(run, risk=risk, model=model),
        jobs(a.paths, a.trials, a.camp, a.develop),
    )
