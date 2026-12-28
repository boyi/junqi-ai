"""Diagnose 039's mine approaches. Fork one decision and return to both frozen policies."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import BASES, Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.clearance import opens_route
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.minefield import blend, field, relevant
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.rescue_replay import finish
from scripts.safe_replay import invariant


def init(model, base, opponent):
    global actor, baseline, other
    torch.set_num_threads(1)
    actor, baseline, other = map(load_actor, (model, base, opponent))


def options(v, j):
    return [
        (x, y)
        for x, y in v.actions
        if (v.board[x] == 1 and y == j) or opens_route(v.board, (x, y), j)
    ]


def approach(rec, path, t, v, old, forked, stats, rng):
    i, j = old
    if v.moved[j] or not 7 <= v.board[i] <= 9:
        return None
    ev = Evidence(v.history)
    g = Guard(v, ev)
    if 11 not in g.known[j]:
        return None
    side, _, target, *_ = rec["events"][t]
    raw = actor.search.distribution(ev, v.history).tolist()
    structural = field(ev, actor.search.field)[j][0]
    enabled = relevant(v, g)
    pred = blend(ev, raw, actor.search.field, actor.search.share) if enabled else raw
    row = {
        "folder": path.parent.name,
        "file": path.name,
        "game": rec["game"],
        "ply": t + 1,
        "old": old,
        "rank": v.board[i],
        "enabled": enabled,
        "net": raw[j][10],
        "prior": structural,
        "p": pred[j][10],
    }
    # Give each game one fork opportunity, independent
    # of the true target. Never select on future events.
    trial = None
    if not forked and j not in BASES and max(raw[j][10], pred[j][10]) >= 0.4:
        if choose(baseline, v) != old:
            raise ValueError("failed to reproduce 039")
        dist = invariant(actor, v, rng)
        trial = v.actions[dist.index(max(dist))]
        row["trial"] = trial
        stats["trials"] += 1
    # Only the referee can now inspect the label.
    row["mine"] = abs(rec["initial"][target]) == 11
    if row["mine"]:
        stats["hits"] += 1
        stats["earlier"] += any(
            options(decision(rec, t - k), j) for k in range(2, min(t, 8) + 1, 2)
        )
    if trial and trial != old:
        board = rec["initial"]
        if side:
            board = [-x for x in board[::-1]]
        after = finish(board, v, trial, baseline, other, 1)
        w = rec["result"][0]
        row.update(
            before=0.5 if w == 2 else int(w == side),
            after=after["score"],
            plies=after["plies"],
            reason=after["reason"],
        )
    return row


def batch(path):
    rng = Random(4840)
    stats, rows = Counter(), []
    for rec in records(path):
        replay(rec)
        side = rec["players"].index("new")
        mem = Memory(private_setup(rec["initial"], side), side, rec["first"])
        forked = False
        stats["games"] += 1
        for t, event in enumerate(rec["events"]):
            if event[0] == side and event[3]:
                old = rotate(event[1:3], side)
                if old[1] < 10:
                    row = approach(
                        rec, path, t, mem.decision(), old, forked, stats, rng
                    )
                    if row:
                        rows.append(row)
                        forked |= "trial" in row
            mem.push(event)
    return stats, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("model", "base", "opponent"):
        p.add_argument(k, type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    paths = [f for folder in a.folders for f in sorted(folder.glob("*.jsonl"))]
    if not paths:
        p.error("no games")
    with ProcessPoolExecutor(
        a.workers, initializer=init, initargs=(a.model, a.base, a.opponent)
    ) as pool:
        reports = list(pool.map(batch, paths))
    print(
        json.dumps(
            {
                "stats": sum((s for s, _ in reports), Counter()),
                "rows": [r for _, group in reports for r in group],
            }
        )
    )
