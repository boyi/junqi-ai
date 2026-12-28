"""Audit actual exchanges separately from the player's pre-move information."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import replay, rotate
from junqi.models.policy import load_actor
from junqi.search.balanced import sample
from junqi.search.evidence import Evidence
from junqi.search.exchange import exchange
from junqi.search.guard import Guard
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.rescue_replay import finish, verify_suffix
from scripts.safe_replay import invariant


def exchanges(record, side, counts):
    """Post-game labels only. No true identity is passed to the player."""
    board = record["initial"].copy()
    events = record["events"]
    found = []
    for t, (p, i, j, outcome, _, _) in enumerate(events):
        if p == side and 7 <= abs(board[i]) <= 9 and outcome == 1:
            counts["senior_captures"] += 1
            if t + 1 < len(events):
                _, x, y, result, _, _ = events[t + 1]
                if j == y and result in (1, 3):
                    counts["retaken"] += 1
                    if abs(board[j]) <= 5:
                        found.append(t)
                        counts["small"] += 1
                        counts["bomb"] += abs(board[x]) == 10
        if outcome != 2:
            board[j] = 0 if outcome == 3 else board[i]
        board[i] = 0
    counts["affected"] += bool(found)
    return found


def analyse(actor, base, rec, t, rng):
    v = decision(rec, t)
    old = choose(base, v)
    weights = invariant(actor, v, rng)
    move = v.actions[weights.index(max(weights))]
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    pred = actor.search.distribution(ev, v.history).tolist()
    worlds = list(sample(v, ev, pred, tag="exchange", count=16))

    def price(a):
        if a[1] in (1, 3, 56, 58):
            return None
        return round(exchange(v.board, guard, worlds, a, actor.search.material), 4)

    return {
        "game": rec["game"],
        "ply": t + 1,
        "old": old,
        "move": move,
        "rank": v.board[old[0]],
        "old_gain": price(old),
        "gain": price(move),
    }


def archive(folder, actor, base, opponent, report):
    # Only the first earlier exchange per affected game. Targets were
    # selected after the fact and cannot estimate a population win rate.
    last = {}
    for case in report["cases"]:
        key = case["file"], case["game"]
        last[key] = min(last.get(key, case["ply"]), case["ply"])
    counts, forks = Counter(), []
    rng = Random(537)
    for path in sorted(folder.glob("*.jsonl")):
        for rec in records(path):
            replay(rec)
            counts["games"] += 1
            side = rec["players"].index("new")
            times = exchanges(rec, side, counts)
            stop = last.get((path.name, rec["game"]), 0)
            if not times or times[0] + 1 >= stop:
                continue
            t = times[0]
            info = analyse(actor, base, rec, t, rng)
            verify_suffix(rec, t, base, opponent)
            if rotate(rec["events"][t][1:3], side) != info["old"]:
                raise ValueError("failed to replay old move")
            v = decision(rec, t)
            board = rec["initial"]
            if side:
                board = [-x for x in board[::-1]]
            info["one"] = finish(board, v, info["move"], base, opponent, 1)
            info["full"] = finish(board, v, info["move"], actor, opponent, 1)
            forks.append(
                dict(
                    file=path.name,
                    threat=stop,
                    winner=rec["result"][0],
                    side=side,
                    **info,
                )
            )
    if not counts["games"] or not forks:
        raise ValueError("no cases")
    return {"counts": counts, "forks": forks}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "base", "folder", "opponent", "report"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = archive(
        a.folder,
        load_actor(a.model),
        load_actor(a.base),
        load_actor(a.opponent),
        json.loads(a.report.read_text()),
    )
    print(json.dumps(result))
