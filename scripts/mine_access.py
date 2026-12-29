"""Where did the option to send an engineer disappear? Offline diagnostics only."""

import argparse
from collections import Counter
from pathlib import Path

from junqi._engine import moves

from junqi.envs.game import BASES, rotate
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard
from junqi.search.mine_risk import engineers, potential
from junqi.search.safety import choices
from junqi.training.branches import decision
from scripts.deadline_pairs import inputs


def reachable(board, target):
    return any(j == target and board[i] == 1 for i, j in moves(board, 0))


def holds(board, target, known):
    """Conservative access test for replies that leave the target in place.

    Overapproximate the other ranks by their individual support. A reply
    moving the target itself rules out a mine. Other quiet replies cannot
    end the game by the draw clock here. This does not claim a winning plan.
    """
    tested = False
    for i, ranks in known.items():
        if i == target:
            continue
        for rank in ranks:
            if rank >= 11:
                continue
            probe = board.copy()
            probe[i] = -rank
            for src, j in moves(probe, 1):
                if src != i:
                    raise ValueError("unexpected mobile token")
                tested = True
                if board[j] == 12:
                    return False
                result = combat(rank, board[j]) if board[j] else 0
                after = board.copy()
                after[i] = 0
                if result != 2:
                    after[j] = 0 if result == 3 else -13
                if not reachable(after, target):
                    return False
    return tested


def access(v, m):
    """Classify access before combat and before consulting any referee labels."""
    src, target = m
    if engineers(v, target):
        return "now"
    if 1 not in v.board:
        return "gone"
    if not any(r == 1 and i not in BASES for i, r in enumerate(v.board)):
        return "hq"
    if v.quiet >= 68:
        return "clock"
    options = []
    for i, j in v.actions:
        if v.board[j]:
            continue
        board = list(v.board)
        board[i], board[j] = 0, board[i]
        if reachable(board, target):
            options.append(((i, j), board))
    if not options:
        return "far"
    guard = Guard(v, Evidence(v.history, stable_sampling=True))
    if guard.danger or guard.forced:
        return "urgent"
    safe = choices(v, guard=guard) - guard.waste - guard.hangs - guard.losses
    options = [(a, b) for a, b in options if a in safe]
    if not options:
        return "unsafe"
    kinds = set()
    for a, b in options:
        if holds(b, target, guard.known):
            kinds.add(
                "clear" if a[0] == src else "stage" if v.board[a[0]] == 1 else "other"
            )
    return next((k for k in ("clear", "stage", "other") if k in kinds), "fragile")


def classify(r):
    for t, event in enumerate(r["events"]):
        p, i, j = event[:3]
        m = rotate((i, j), p)
        if m[1] >= 10 or not event[3]:
            continue
        v = decision(r, t)
        if not potential(v, m):
            continue
        state = access(v, m)
        before = t >= 2 and bool(engineers(decision(r, t - 2), m[1]))
        yield state, before, abs(r["initial"][j]) == 11


def report(source):
    counts = Counter()
    for row in inputs(source):
        for r in row["pair"]:
            for state, before, mine in classify(r):
                counts["all", state] += 1
                if mine:
                    counts["mine", state] += 1
                    if before:
                        counts["previous", state] += 1
    print(source.stem, sorted(counts.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path, nargs="+")
    for s in parser.parse_args().sources:
        report(s)
