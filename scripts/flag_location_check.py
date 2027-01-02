"""Check that the original shot at the flag survives every legal counter."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import flag_location_trial as trial
from scripts import route_variants
from scripts.branch_audit import unchanged

swap = trial.data.swap


def replay(b, f, h):
    env = Game(b, f)
    for e in h:
        if env.step(tuple(e[1:3])) != e:
            raise ValueError("incorrect public prefix")
    return env


def replies(b, f, h, plan):
    """Actual referee, including the blockade and quiet clock. Seat zero attacks."""
    env = replay(b, f, h)
    first = env.step(plan.contact)
    if not first[3]:
        raise ValueError("contact must reset the clock")
    if env.is_terminal():
        if env.get_rewards()[0] != 1:
            raise ValueError("lost during contact")
        return Counter(terminal=1)
    totals = Counter()
    own = private_setup(b, 0)
    hit = b[plan.probe[1]] == -12
    for move in env.get_legal_actions():
        other = replay(b, f, h + [first])
        reply = other.step(move)
        if other.is_terminal():
            raise ValueError("opponent can finish first")
        v = reconstruct(own, 0, f, h + [first, reply])
        follow = plan.follow(v)
        if hit:
            if (
                follow != plan.probe
                or other.step(follow)[3] != 4
                or other.get_rewards()[0] != 1
            ):
                raise ValueError("not a guaranteed flag win")
            totals["wins"] += 1
        elif follow is None:
            if v.board[4 - plan.probe[1]] != -12:
                raise ValueError("lost probe without a disclosure")
            totals["disclosed"] += 1
        else:
            if follow != plan.probe or follow not in other.get_legal_actions():
                raise ValueError("missing probe")
            totals["retained"] += 1
    return totals


def audit(v, f, h, plan, boards):
    totals = Counter()
    for b in boards:
        for army in (b, swap(b)):
            list(unchanged(v, army, f, h))
            totals.update(replies(army, f, h, plan))
        totals["pairs"] += 1
    return totals


def check(g, r, player):
    if [g["group"], g["game"], g["side"]] != r["key"]:
        raise ValueError("incorrect role")
    if "ply" not in r:
        if r["base"] != r["score"]:
            raise ValueError("score changed without an intervention")
        return Counter()
    b, f, h = g["board"], g["first"], r["prefix"]
    old, new = tuple(r["old"]), tuple(r["new"])
    if len(h) != r["ply"] or r["hit"] != (b[old[1]] == -12):
        raise ValueError("inconsistent probe label or ply")
    for label, score, m in (("original", "base", old), ("suffix", "score", new)):
        if (
            r[label][0][:3] != [0, *m]
            or trial.games.ev.arena.result(b, f, h + r[label]) != r[score]
        ):
            raise ValueError("wrong suffix")
    v = reconstruct(private_setup(b, 0), 0, f, h)
    pending = trial.plan.Pending(v, new, old)
    strict = trial.plan.Player(player.base, player.model)
    accept = trial.plan.protect(v, new)
    for army in (b, swap(b)):
        for args in unchanged(v, army, f, h):
            original, state = player.base.step(*args)
            if rotate(original, args[1]) != old or player.step(*args) != (
                rotate(new, args[1]),
                pending,
            ):
                raise ValueError("different move or commitment")
            # If vetoed we enter the original HQ immediately. If accepted the
            # pending step is identical. Either way the probe or a disclosure
            # resolves the flag, preventing any later intervention.
            expected = (rotate(new, args[1]), pending) if accept else (original, state)
            if strict.step(*args) != expected:
                raise ValueError("unexpected guarded decision")
    boards = [b, *route_variants.draws(v, 6, 18601)]
    totals = audit(v, f, h, pending, boards)
    if accept:
        totals["accepted"] += 1
        totals["wins_kept" if r["hit"] else "false_hq"] += 1
        totals["base"] += r["base"]
        totals["score"] += r["score"]
    return totals


def validate(source, rows):
    trial.games.ev.web.setup()
    model = trial.load()
    player = trial.plan.Player(trial.save_trial.incumbent(), model, wide=True)
    totals = Counter()
    cases = (g for g in source if trial.screen(g, model))
    for g, row in zip(cases, rows, strict=True):
        totals.update(check(g, row, player))
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--previous", type=Path)
    p.add_argument("--changes", type=Path)
    args = p.parse_args()
    with args.results.open() as results:
        print(
            validate(
                trial.source(args.paths, args.changes, args.previous),
                map(json.loads, results),
            )
        )
