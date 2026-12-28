"""Measure newly opened replies using only pre-move evidence, then check the transcript."""

import argparse
import json
from pathlib import Path

from junqi._engine import moves

from junqi.envs.game import rotate
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.training.branches import decision
from junqi.training.storage import records


def exits(v, target, step):
    """Ordinary enemy railway moves into our half newly enabled by vacating a square."""
    if step not in v.actions or v.board[step[1]] or v.board[target] != -13:
        raise ValueError("expected a legal step into an empty cell and a masked target")
    possible = Guard(v, Evidence(v.history)).known[target]
    rank = next((r for r in range(2, 11) if r in possible), None)
    if rank is None:
        return []
    # All non-engineer mobile ranks have identical railway geometry.
    board = list(v.board)
    board[target] = -rank

    def reachable(b):
        return {j for i, j in moves(b, 1) if i == target and j >= 30}

    return sorted(reachable(after(board, *step)) - reachable(board))


def describe(rec, case):
    t = case["ply"] - 1
    s = rec["players"].index("new")
    target = case["old"][1]
    step = tuple(case["move"])
    if rec["events"][t][0] != s or rotate(rec["events"][t][1:3], s) != step:
        raise ValueError("unmatched move")
    v = decision(rec, t)
    options = exits(v, target, step)
    # Consult future events only after computing the set of possible replies.
    response = (
        rotate(rec["events"][t + 1][1:3], s) if t + 1 < len(rec["events"]) else None
    )
    used = bool(response and response[0] == target and response[1] in options)
    left = bool(response and response[0] == target)
    return {
        **case,
        "exits": options,
        "response": response,
        "used": used,
        "left": left,
        "attack_available": not left and case.get("available", False),
        "attacked": not left and case.get("cleared", False),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("audit", type=Path)
    a = p.parse_args()
    for case in records(a.audit):
        if case["kind"] == "route":
            rows = list(records(a.folder / case["file"]))
            print(json.dumps(describe(rows[case["game"] - 1], case)))
