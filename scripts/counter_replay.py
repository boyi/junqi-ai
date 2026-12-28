"""Label hits on stationary officers after play, then fork from the public prefix."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch
from junqi._engine import counterattacks, moves

from junqi.envs.game import BASES, CAMPS, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.balanced import sample
from junqi.search.evidence import Evidence
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.rescue_replay import finish
from scripts.safe_replay import invariant


def hits(rec, side, counts):
    # Diagnostic only. Board identities go neither to the actor nor the sampler.
    board = rec["initial"].copy()
    found = []
    events = rec["events"]
    counts["games"] += 1
    for t, (p, i, j, outcome, _, _) in enumerate(events):
        if p == side and t + 1 < len(events):
            _, x, y, result, _, _ = events[t + 1]
            rank = abs(board[i if j == y else y])
            if result in (1, 3) and 7 <= rank <= 9:
                counts["senior"] += 1
                if j != y:
                    counts["elsewhere"] += 1
                    counts["bomb"] += abs(board[x]) == 10
                    counts["quiet"] += outcome == 0
                    counts["existing" if (x, y) in moves(board, 1 - p) else "new"] += 1
                    counts["camp"] += any(
                        a == y and b in CAMPS for a, b in moves(board, p)
                    )
                    found.append(t)
        if outcome != 2:
            board[j] = 0 if outcome == 3 else board[i]
        board[i] = 0
    counts["affected"] += bool(found)
    return found


def prices(actor, view, actions):
    ev = Evidence(view.history)
    pred = actor.search.distribution(ev, view.history).tolist()
    worlds = list(sample(view, ev, pred, tag="exchange", count=16))
    valid = [m for m in actions if m[1] not in BASES]
    costs = counterattacks(view.board, worlds, valid, actor.search.material)
    table = {m: [round(x, 4) for x in row] for m, row in zip(valid, costs, strict=True)}
    return [table.get(m) for m in actions]


def init(model, base, opponent):
    global actor, baseline, other
    torch.set_num_threads(1)
    actor, baseline, other = map(load_actor, (model, base, opponent))


def fork(rec, side, t, rng):
    view = decision(rec, t)
    old = rotate(rec["events"][t][1:3], side)
    if old != choose(baseline, view):
        raise ValueError("cannot reproduce recorded policy")
    new = choose(actor, view)
    if new == old:
        return
    dist = invariant(actor, view, rng)
    if view.actions[dist.index(max(dist))] != new:
        raise ValueError("changed after substitution")
    # The actors have already chosen. Only now unmask the board for scoring.
    board = rec["initial"]
    if side:
        board = [-r for r in board[::-1]]
    effect = finish(board, view, new, baseline, other, 1)
    w = rec["result"][0]
    return {
        "game": rec["game"],
        "ply": t + 1,
        "old": old,
        "move": new,
        "reply": rotate(rec["events"][t + 1][1:3], side),
        "estimates": prices(actor, view, [old, new]),
        "before": 0.5 if w == 2 else int(w == side),
        "after": effect["score"],
        "plies": effect["plies"],
        "reason": effect["reason"],
    }


def batch(path):
    rng = Random(47039)
    counts, cases = Counter(), []
    for rec in records(path):
        replay(rec)
        side = rec["players"].index("new")
        times = hits(rec, side, counts)
        if times:
            report = fork(rec, side, times[0], rng)
            if report:
                cases.append(dict(folder=path.parent.name, file=path.name, **report))
    return counts, cases


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "base", "opponent"):
        p.add_argument(name, type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    files = [path for folder in a.folders for path in sorted(folder.glob("*.jsonl"))]
    if not files:
        p.error("no games")
    with ProcessPoolExecutor(
        a.workers, initializer=init, initargs=(a.model, a.base, a.opponent)
    ) as pool:
        rows = list(pool.map(batch, files))
    print(
        json.dumps(
            {
                "counts": sum((x for x, _ in rows), Counter()),
                "cases": [x for _, group in rows for x in group],
            }
        )
    )
