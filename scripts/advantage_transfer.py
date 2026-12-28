"""Replay every proposal on the untouched validation half with full 039 search."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.models.policy import load_actor
from junqi.search.advantage import RAID, model, score
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts import advantage_train
from scripts.check_draws import choose
from scripts.rescue_replay import finish


def init(frozen, baseline, candidate):
    global old, actor
    advantage_train.init(baseline)
    old, actor = map(load_actor, (frozen, candidate))


def passes(x, coef, margin):
    return x[RAID] <= 0 and score(coef, x) > margin


def check(job):
    rec, row = job
    t = row["ply"] - 1
    regenerated = advantage_train.candidate(rec, t, True)
    if not regenerated:
        raise ValueError("missing candidate")
    proposal, _ = regenerated
    # Match the regenerated action pair, exposure, predicted gains, and layout hash.
    if json.loads(json.dumps(proposal)) != {
        k: v for k, v in row.items() if k != "scores"
    }:
        raise ValueError("different paired observation")
    v = decision(rec, t)
    coef, margin = actor.search.advantage
    accepted = passes(row["check"], coef, margin)
    actions = [tuple(m) for m in row["actions"]]
    if choose(actor, v) != actions[int(accepted)]:
        raise ValueError("recorded gate differs from policy")
    board = rec["initial"]
    if rec["events"][t][0]:
        board = [-x for x in reversed(board)]
    full = [finish(board, v, m, old, old, 1)["score"] for m in actions]
    return {
        "game": rec["game"],
        "ply": t + 1,
        "accepted": accepted,
        "quick": row["scores"],
        "full": full,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("frozen", "baseline", "candidate", "fit", "games", "samples"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    params = json.loads(a.fit.read_text())
    coef, margin = model(params["weights"], params["margin"])
    data = list(records(a.samples))
    games = {r["game"]: r for r in records(a.games)}
    jobs = [
        (games[r["game"]], r)
        for r in data[len(data) // 2 :]
        if passes(r["x"], coef, margin)
    ]
    if not jobs or len(jobs) != params["test"]["proposals"]:
        p.error("wrong held-out proposal count")
    with ProcessPoolExecutor(
        a.workers, initializer=init, initargs=(a.frozen, a.baseline, a.candidate)
    ) as pool:
        for result in pool.map(check, jobs):
            print(json.dumps(result), flush=True)
