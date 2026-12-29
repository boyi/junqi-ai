"""Offline attribution of lost engineer access before a recorded senior attack."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.envs.game import BASES, rotate
from junqi.search.mine_risk import potential
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.deadline_pairs import inputs
from scripts.mine_access import access, reachable


def measure(v, j):
    if reachable(v.board, j):
        return "now"
    if not any(r == 1 and i not in BASES for i, r in enumerate(v.board)):
        return "out"
    for i, k in v.actions:
        if v.board[k]:
            continue
        b = list(v.board)
        b[i], b[k] = 0, b[i]
        if reachable(b, j):
            return "one"
    return "far"


def trace(r, t, turns):
    p = r["events"][t][0]
    m = rotate(r["events"][t][1:3], p)
    v = decision(r, t)
    if not potential(v, m):
        raise ValueError("expected an unmoved senior target")
    j = m[1]
    result = [measure(v, j)]
    steps = []
    for n in range(1, turns + 1):
        k = t - 2 * n
        if k < 0:
            break
        u = decision(r, k)
        if u.moved[j] or u.board[j] != -13:
            raise ValueError("bad origin")
        result.append(measure(u, j))
        i, d = rotate(r["events"][k][1:3], p)
        # The other player's view masks our engineers. Reconstruct occupancy
        # instead, preserving our own identities and using only public combat.
        board = list(u.board)
        outcome = r["events"][k][3]
        if outcome != 2:
            board[d] = 0 if outcome == 3 else board[i]
        board[i] = 0
        fleet = [i for i, rk in enumerate(board) if rk == 1 and i not in BASES]
        steps.append([u.board[i], outcome, reachable(board, j), len(fleet), i, d])
    return {
        "t": t,
        "j": j,
        "category": access(v, m),
        "reach": result,
        "steps": steps,
        "mine": abs(r["initial"][r["events"][t][2]]) == 11,
    }


def row(game, turns):
    for t, e in enumerate(game["events"]):
        if not e[3] or rotate(e[1:3], e[0])[1] >= 10:
            continue
        if potential(decision(game, t), rotate(e[1:3], e[0])):
            yield trace(game, t, turns)


def run(source, output, turns):
    output.touch(exist_ok=False)
    for r in inputs(source):
        append(
            output,
            [{"key": r["key"], "pair": [list(row(g, turns)) for g in r["pair"]]}],
        )
    data = [x for r in records(output) for group in r["pair"] for x in group]
    for category in ("all", "far", "other"):
        filtered = [
            x
            for x in data
            if x["mine"]
            and (
                category == "all"
                or x["category"] == category
                or (category == "other" and x["category"] not in ("far", "now"))
            )
        ]
        print(category, len(filtered), Counter(x["category"] for x in filtered))
        for size in (1, 2, 4, turns):
            counts = Counter()
            for x in filtered:
                reach = x["reach"][1 : size + 1]
                counts["coverage"] += int(len(reach) >= size)
                counts["now"] += int("now" in reach)
                counts["near"] += int(bool({"one", "now"}.intersection(reach)))
            print(size, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--turns", type=int, default=8)
    run(**vars(parser.parse_args()))
