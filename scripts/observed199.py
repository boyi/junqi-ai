"""Run on the recording host. Export only aggregated diagnostic counts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game, moves

from junqi import challenge191
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.flag_signal import draws
from junqi.search.guard import after
from junqi.search.rescue import Defence
from scripts.branch_audit import unchanged
from scripts.reexposure_audit import human


def classify(v, m):
    i, j = m
    if v.board[i] != 1 or v.board[j]:
        return
    return any(dst == j for _, dst in moves(after(Defence(v).guard.possible, i, j), 1))


def cold_start(engine, b, f, h, v):
    original = None
    for army in [b, *draws(v, 2, 19908)]:
        for args in unchanged(v, army, f, h):
            a, s = engine.step(*args)
            pair = rotate(a, args[1]), s
            if original is not None and original != pair:
                raise ValueError("decision depends on hidden information")
            original = pair
    return original[0]


def shelter_counts(engine, b, f, h, v, played):
    from junqi.search import army_retreat

    c = Counter()
    if 8 not in v.board[30:] or not h:
        return c
    c["commander_home"] += 1
    c["historical_alert"] += int(bool(army_retreat.options(engine.actor, v, played)))
    wrapper = army_retreat.Player(engine)
    args = private_setup(b, 0), 0, f, h
    a, post = wrapper.step(*args)
    if isinstance(post, army_retreat.Cover):
        old = cold_start(engine, b, f, h, v)
        if old == a or a != cold_start(wrapper, b, f, h, v):
            raise ValueError("inconsistent shelter decision")
        c["cold_shelter"] += 1
    return c


def observe(b, f, h, engine=None, *, army=False):
    g = Game(b, f)
    mem = Memory(private_setup(b, 0), 0, f)
    c = Counter(games=1)
    for k, e in enumerate(h):
        m = tuple(e[1:3])
        flag = None
        if not e[0]:
            c["decisions"] += 1
            v = mem.decision()
            if army:
                c.update(shelter_counts(engine, b, f, h[:k], v, m))
            flag = classify(v, m)
            if flag is not None and k + 1 < len(h):
                c["quiet_engineer"] += 1
                c["possible_attack"] += int(flag)
                if flag and engine is not None:
                    a = cold_start(engine, b, f, h[:k], v)
                    c["cold_same"] += int(a == m)
                    c["cold_exposed"] += int(bool(classify(v, a)))
        if g.step(m) != e:
            raise ValueError("referee mismatch")
        mem.push(e)
        if flag is None or g.is_terminal():
            continue
        if k + 1 >= len(h) or not h[k + 1][0]:
            raise ValueError("missing opponent")
        # Only the referee sees the legal replies and what the human chose.
        reachable = any(dst == m[1] for _, dst in g.get_legal_actions())
        if reachable and not flag:
            raise ValueError("underestimated opponent mobility")
        c["actual_attack_available"] += int(reachable)
        reply = h[k + 1]
        if reply[2] == m[1]:
            if not reachable or reply[3] not in (1, 3):
                raise ValueError("invalid attack")
            c["captured" if reply[3] == 1 else "traded"] += 1
    if not g.is_terminal():
        raise ValueError("incomplete match")
    c[{1: "win", 0: "draw", -1: "loss"}[g.get_rewards()[0]]] += 1
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--army", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    engine = challenge191.load()[1].player
    total = Counter()
    for b, f, h in human(a.source):
        total.update(observe(b, f, h, engine, army=a.army))
    print(json.dumps(total, sort_keys=True))
