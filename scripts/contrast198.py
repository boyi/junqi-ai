"""Check the public pairs and rescore the one-decision intervention with a veto."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, rotate
from junqi.search import engineer_watch
from scripts import drill198
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player


def bluff(b, right):
    """An officer can repeat the straight path. Only the referee sees the swap."""
    a = b.copy()
    i = 28 if right else 26
    j = next(j for j in range(25) if -7 <= a[j] <= -2)
    a[i], a[j] = a[j], a[i]
    return a


def result(b, h, action, row):
    tail = row["tail"]
    if not tail or tail[0][:3] != [0, *action]:
        raise ValueError("wrong first move")
    y = games.ev.arena.result(b, 0, h + tail)
    if y != row["score"]:
        raise ValueError("wrong result")
    return y


def check(case, row):
    i, b, right = case
    if row["i"] != i:
        raise ValueError("wrong case")
    (h0, v0), (h, v) = drill198.twins(b, right)
    straight, old, move = (tuple(row[k]) for k in ("straight", "turn", "chosen"))
    original, post = player().step(private_setup(b, 0), 0, 0, h0)
    if original != straight:
        raise ValueError("different straight control")
    for args in unchanged(v0, bluff(b, right), 0, h0):
        p = engineer_watch.Player(player())
        m, z = p.step(*args)
        if rotate(m, args[1]) != straight or z != post or p.trial:
            raise ValueError("different decision on a concealed substitution")

    counts = Counter(changed_by_path=int(straight != old))
    root = (private_setup(b, 0), 0, 0, h)
    a, state = player().step(*root)
    if old != a:
        raise ValueError("different control on the turn")
    p = engineer_watch.Player(player())
    chosen, after = p.step(*root)
    if old == move:
        if (
            p.trial
            or (chosen, after) != (old, state)
            or any(k in row for k in ("before", "after"))
        ):
            raise ValueError("unexpected intervention")
        return counts
    if not p.trial or p.trial[2].move != move or p.trial[0] != v:
        raise ValueError("different search decision")
    take = p.trial[-1]
    if (take and chosen != move) or (not take and (chosen, after) != (old, state)):
        raise ValueError("wrong veto")
    # Check the final decision including its pending plan independently.
    for args in unchanged(v, b, 0, h):
        if args[1]:
            q = engineer_watch.Player(player())
            m, z = q.step(*args)
            if rotate(m, args[1]) != chosen or z != after or q.trial != p.trial:
                raise ValueError("asymmetric follow-up")
    y = result(b, h, old, row["before"])
    z = result(b, h, move, row["after"])
    counts.update(
        search=1, kept=int(take), baseline=y, points197=z, points198=z if take else y
    )
    counts["197", z - y] += 1
    counts["198", z - y if take else 0] += 1
    print(i + 1, old, move, take, y, z)
    return counts


def report(split, path):
    games.ev.web.setup()
    stats = Counter()
    with path.open() as f:
        for case, row in zip(drill198.checked(split), map(json.loads, f), strict=True):
            stats.update(check(case, row))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=drill198.SEEDS)
    p.add_argument("path", type=Path)
    a = p.parse_args()
    report(a.split, a.path)
