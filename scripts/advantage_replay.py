"""At the first differing move, revert both seats to 039 and compare to fast rollouts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import replay
from junqi.models.policy import load_actor
from junqi.search.advantage import (
    CHECK,
    PROPOSAL,
    RAID,
    features,
    score,
    shortlist,
    skips_capture,
)
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.tree import Simulation
from junqi.training.branches import decision, finish
from junqi.training.storage import records
from scripts.exchange_pairs import change
from scripts.rescue_replay import finish as complete
from scripts.teach_probe import best


def init(model, base, extended):
    global actor, old, defender
    torch.set_num_threads(1)
    actor, old, defender = map(load_actor, (model, base, extended))


@torch.no_grad()
def explain(v):
    dist = probabilities(defender, v)
    start = best(v, dist)
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    actions = shortlist(v, guard, dist)
    if actions is None or (
        actor.search.keep_capture and skips_capture(v, guard, actions)
    ):
        return start, None, []
    pred = defender.search.distribution(ev, v.history).tolist()
    coef, margin = actor.search.advantage
    checks = []
    for tag in (PROPOSAL, CHECK):
        x = features(defender, v, ev, pred, dist, actions, tag)
        if x is None:
            return start, None, checks
        gain = score(coef, x)
        checks.append({"estimate": gain, "risk": x[RAID]})
        if x[RAID] > 0 or gain <= margin:
            return start, None, checks
    return start, actions[1], checks


def compare(rec, info):
    t = info["ply"] - 1
    v = decision(rec, t)
    start, alt, checks = explain(v)
    if info["move"] != (alt or start):
        raise ValueError("changed move differs from both explanations")
    # Access the referee layouts only after the public comparison is complete.
    board = rec["initial"]
    if rec["events"][t][0]:
        board = [-x for x in reversed(board)]
    actions = (info["old"], info["move"])
    sims = []
    for m in actions:
        s = Simulation(board, v.history)
        if s.decision() != v:
            raise ValueError("inconsistent observation")
        s.move(m)
        sims.append(s)
    quick = finish(old, sims)
    full = [complete(board, v, m, old, old, 1)["score"] for m in actions]
    return {
        **info,
        "extended": start,
        "checks": checks,
        "switched": alt is not None,
        "quick": quick,
        "full": full,
    }


def batch(path):
    rows = list(records(path))
    if len(rows) != 32:
        raise ValueError("expected 32 games")
    # Sample a board before looking for disagreements, even if neither game changes.
    rng = Random(54421 + int(path.stem))
    index = 4 * rng.randrange(8)
    cases = []
    for first in (0, 1):
        l, r = rows[index + first], rows[index + first + 2]
        for game in (l, r):
            replay(game)
        if (
            l["initial"] != r["initial"]
            or l["first"] != r["first"]
            or l["players"] != r["players"][::-1]
        ):
            raise ValueError("not a matched swap")
        info = change(l, r, actor, old, rng)
        if info:
            cases.append(compare(l if l["game"] == info["game"] else r, info))
    return {
        "group": path.parent.name,
        "batch": path.name,
        "board": index // 4,
        "cases": cases,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "base", "extended"):
        p.add_argument(name, type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    files = [f for d in a.folders for f in sorted(d.glob("*.jsonl"))]
    if not files:
        p.error("no games")
    with ProcessPoolExecutor(
        a.workers, initializer=init, initargs=(a.model, a.base, a.extended)
    ) as pool:
        for row in pool.map(batch, files):
            print(json.dumps(row), flush=True)
