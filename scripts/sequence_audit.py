"""Replay entire games, tracking two successive losses to the same moving token."""

import argparse
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import Memory, private_setup
from junqi.models.survivor import candidate
from junqi.search.evidence import ORIGINS
from junqi.search.rescue import Defence
from junqi.search.sequence import covered
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.contact_trial import index, reference
from scripts.convert_audit import examine


def streaks(events):
    """Use token identities from public moves. A trade ends a streak."""
    tokens = {i: i for i in ORIGINS}
    previous = {}
    counts = Counter()
    for t, (side, i, j, result, *_) in enumerate(events):
        if side:
            token = tokens.pop(i)
            if result in (0, 1, 4):
                tokens[j] = token
        elif result:
            token = tokens[j]
            if result != 2:
                del tokens[j]
        else:
            continue
        if result != (1 if side else 2):
            continue
        if token in previous:
            last, who = previous[token]
            if t - last <= 2:
                counts["double_loss"] += 1
                if not side:
                    counts["failed_reply"] += 1
                if not who and not side:
                    counts["repeat_attack"] += 1
        previous[token] = t, side
    return counts


def replay(b, first, events, points, changes, deep):
    game = Game(b, first)
    mem = Memory(private_setup(b, 0), 0, first)
    totals = streaks(events)
    by_turn = {z["t"]: z for z in changes}
    if len(by_turn) != len(changes):
        raise ValueError("repeated turn")
    for t, e in enumerate(events):
        p, i, j, result, *_ = e
        if not p:
            v = mem.decision()
            m = i, j
            if list(v.board) != list(game.get_observation(0)[0]) or m not in v.actions:
                raise ValueError("wrong view")
            if deep:
                totals.update(examine(v, m))
            else:
                totals["decisions"] += 1
            z = by_turn.pop(t, None)
            if z:
                if tuple(z["move"]) != m or tuple(z["old"]) not in v.actions:
                    raise ValueError("wrong intervention")
                x = z["exchange"]
                if x:
                    d = Defence(v)
                    old = tuple(z["old"])
                    if not (
                        candidate(v, old)
                        and x["move"] == z["move"]
                        and x["reason"] == z["mode"]
                        and m != old
                        and d.check([m], 3, True)
                    ):
                        raise ValueError("uncertified exchange")
                    if sorted(d.guard.known[old[1]]) != x["ranks"]:
                        raise ValueError("incomplete rank support")
                    totals[x["reason"]] += 1
                    if x["reason"] == "wait" and not covered(v, old, m, d.guard.known):
                        totals["uncovered"] += 1
                    if result == 2:
                        totals["substitute_lost"] += 1
        mem.push(e)
        if game.step((i, j)) != e:
            raise ValueError("invalid event")
    if by_turn or not game.is_terminal() or (1 + game.get_rewards()[0]) / 2 != points:
        raise ValueError("wrong terminal state")
    totals["games"] += 1
    return totals


def audit(sources, parent, main, archive, deep):
    old, new = Counter(), Counter()
    mode = None
    changed = Counter()
    for (_, row), p, q, test in zip(
        grouped(sources), records(parent), records(main), records(archive), strict=True
    ):
        a, b, c = (index(row, r) for r in (p, q, test))
        mode = mode or test["policy"]
        if mode != test["policy"]:
            raise ValueError("mixed variants")
        for f, r in enumerate(row["pair"]):
            for side in (0, 1):
                key = f, side
                events, points, _ = reference(r, side, a.get(key), b.get(key))
                board = [-x for x in r["initial"][::-1]] if side else r["initial"]
                control = replay(board, f ^ side, events, points, [], deep)
                old.update(control)
                if key not in c:
                    new.update(control)
                    continue
                g = c[key]
                z = g["trace"][0]
                t = z["t"]
                if (
                    g["base"] != points
                    or events[t][:3] != [0, *z["old"]]
                    or not z["exchange"]
                ):
                    raise ValueError("different prefix")
                line = g["line"]
                after = replay(
                    board,
                    f ^ side,
                    events[:t] + line["events"],
                    line["score"],
                    g["trace"],
                    deep,
                )
                new.update(after)
                changed[after["double_loss"] - control["double_loss"]] += 1
    if mode != "exposed" and new["uncovered"]:
        raise ValueError("uncovered wait")
    return mode, old, new, changed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("parent", type=Path)
    p.add_argument("main", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--deep", action="store_true")
    mode, old, new, changed = audit(**vars(p.parse_args()))
    print("096", old)
    print(mode, new)
    print("streak count changes in modified games", changed)
