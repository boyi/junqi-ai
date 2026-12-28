"""Replay only games where preserving a proved commander capture can change play."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.advantage import captures_commander
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.rescue_replay import screened
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def opportunity(v):
    if not any(v.board[i] == 10 and v.board[j] < 0 for i, j in v.actions):
        return False
    guard = Guard(v, Evidence(v.history))
    return any(captures_commander(v, guard, m) for m in v.actions)


def score(result, p):
    return 0.5 if result[0] == 2 else int(result[0] == p)


@torch.no_grad()
def examine(rec, original, protected, opponent):
    """The input must be a game of the original model against the same opponent."""
    replay(rec)
    p = rec["players"].index("new")
    mem = Memory(private_setup(rec["initial"], p), p, rec["first"])
    rng = Random(54482)
    checks = 0
    for t, event in enumerate(rec["events"]):
        if event[0] == p:
            v = mem.decision()
            if opportunity(v):
                checks += 1
                old = rotate(event[1:3], p)
                if choose(original, v) != old:
                    raise ValueError("unexpected original policy")
                new = best(v, invariant(protected, v, rng))
                if new != old:
                    if not captures_commander(v, Guard(v, Evidence(v.history)), new):
                        raise ValueError("changed move does not take a commander")
                    break
        mem.push(event)
    else:
        return {"checks": checks}

    # Rebuild the referee and the second observation only after deciding to fork.
    game = replay(rec, stop=t)
    other = Memory(private_setup(rec["initial"], 1 - p), 1 - p, rec["first"])
    for past in rec["events"][:t]:
        other.push(past)
    follow = []
    counts = Counter()
    risks = []
    while not game.is_terminal():
        if game.current_player() == p:
            state = mem.decision()
            m = choose(protected, state) if follow else new
            if screened(state, m, counts):
                risks.append(t + len(follow) + 1)
            action = rotate(m, p)
        else:
            action = rotate(choose(opponent, other.decision()), 1 - p)
        step = game.step(action)
        mem.push(step)
        other.push(step)
        follow.append(step)
    result = game.result()
    replay(dict(rec, events=rec["events"][:t] + follow, result=result))
    return {
        "checks": checks,
        "game": rec["game"],
        "ply": t + 1,
        "old": old,
        "new": new,
        "score": [score(r, p) for r in (rec["result"], result)],
        "screen": counts,
        "alerts": risks,
        "suffix": follow,
        "result": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("original", "protected", "opponent"):
        parser.add_argument(name, type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    actors = [
        load_actor(path) for path in (args.original, args.protected, args.opponent)
    ]
    a, b = [m.search for m in actors[:2]]
    if a.keep_capture or not b.keep_capture or a.advantage != b.advantage:
        parser.error("expected matching 044 and 044b parameters")
    for d in args.folders:
        files = sorted(d.glob("*.jsonl"))
        if not files:
            parser.error("no games")
        for f in files:
            for rec in records(f):
                row = examine(rec, *actors)
                if row["checks"]:
                    print(
                        json.dumps(dict(folder=d.name, file=f.name, **row)), flush=True
                    )
