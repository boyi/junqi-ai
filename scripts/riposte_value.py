"""Evaluate a locked return head with fresh decisions on both physical seats."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.search import crossfire
from scripts import handoff_trial, riposte_report
from scripts import reexposure_games as games
from scripts.replan_eval import summary


def run(job, *, model, weights):
    g, r = job
    _, item = riposte_report.compare(g, r)
    if not item:
        return {"base": g["score"], "score": g["score"]}
    base = games.ev.web.player
    line, y, *_ = games.verified(
        g["board"], g["first"], lambda: (crossfire.Learned(base, model, weights), base)
    )
    use = line != g["events"]
    if use and line != g["events"][: item["t"]] + r["suffix"]:
        raise ValueError("unexpected trajectory")
    return {"key": item["key"], "base": g["score"], "score": y, "use": use}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    train = json.loads(a.train.read_text().splitlines()[-1])
    w = crossfire.learn(train["forks"])
    head = json.loads(a.policy.read_text())["full"]
    with a.trial.open() as f:
        pairs = zip(handoff_trial.source([a.source]), map(json.loads, f), strict=True)
        games.write(a.output, a.workers, partial(run, model=head, weights=w), pairs)
    with a.output.open() as f:
        data = list(map(json.loads, f))
    y = [r["score"] for r in data]
    print(
        "learned",
        sum(r.get("use", False) for r in data),
        sum(y),
        summary(y, [r["base"] for r in data], 8),
    )
