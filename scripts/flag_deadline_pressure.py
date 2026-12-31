"""Reach the last quiet turn with an alternative attack on either HQ."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.agents.baselines import threats
from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search.guard import entrances
from scripts import flag_deadline_eval as ev
from scripts import route_cases


def alternatives(view):
    # Enumerate both doors even when the flag's location is still unknown.
    doors = entrances(1) | entrances(3)
    return [m for m in view.actions if m[1] in doors and not view.board[m[1]]]


def after(b, first, prefix, m):
    game = Game(b, first)
    for e in prefix:
        if list(game.step(tuple(e[1:3]))) != e:
            raise ValueError("bad prefix")
    result = list(game.step(m))
    if result[3]:
        raise ValueError("not a quiet entry")
    if game.is_terminal():
        return None
    return prefix + [result]


def opportunities(b, first, h, counts):
    quiet = 0
    for t, e in enumerate(h):
        if quiet == 69:
            counts["original"] += 1
            side = e[0]
            v = reconstruct(private_setup(b, side), side, first, h[:t])
            counts["original_threats"] += bool(threats(v))
        if quiet == 68:
            counts["before"] += 1
            attacker = e[0]
            v = reconstruct(private_setup(b, attacker), attacker, first, h[:t])
            for alt in alternatives(v):
                move = rotate(alt, attacker)
                if move == tuple(e[1:3]):
                    continue
                counts["alternatives"] += 1
                line = after(b, first, h[:t], move)
                if not line:
                    continue
                if attacker == 0:
                    home = [-x for x in reversed(b)]
                    hist = [list(reverse(a)) for a in line]
                else:
                    home = b
                    hist = line
                who = first ^ (1 - attacker)
                u = reconstruct(private_setup(home, 0), 0, who, hist)
                if u.quiet != 69:
                    raise ValueError("wrong deadline")
                if threats(u):
                    counts["pressure"] += 1
                    yield home, who, hist
        quiet = 0 if e[3] else quiet + 1


def cases(inputs, counts):
    for key, b, first, h in inputs:
        counts["games"] += 1
        for board, who, line in opportunities(b, first, h, counts):
            own = private_setup(board, 0)
            p = ev.Player(ev.pe.controller("119"))
            p.step(own, 0, who, line)
            if p.offer:
                counts["single"] += 1
                counts["changed"] += bool(p.change)
                yield key, board, who, line, p.offer


def fast(source, count):
    for n, pair in route_cases.archive(source, 4500122, count):
        for row in pair:
            yield (n, row["first"]), row["initial"], row["first"], row["events"]


def searched(runs):
    for g, (_, rows) in ev.pe.ev.datasets(runs).items():
        for i, r in enumerate(rows, 1):
            yield (g, i), r["board"], r["first"], r["events"]


@torch.no_grad()
def run(runs, source, count, output):
    ev.arena.search.setup()
    result = {}
    for label, inputs in (("fast", fast(source, count)), ("searched", searched(runs))):
        c = Counter()
        work = list(cases(inputs, c))
        print(label, c, flush=True)
        rows = []
        for key, b, first, h, expected in work:
            base, single, quiet = ev.both(
                "119", b, first, h, expected, states=[None, None]
            )
            rows.append(
                {
                    "key": key,
                    "at": len(h),
                    "last": h[-1],
                    "base": base,
                    "single": single,
                    "quiet": quiet,
                    "variants": ev.variants(
                        "119",
                        {"board": b, "events": h, "first": first},
                        expected,
                        handoff=True,
                    ),
                }
            )
            print(key, len(h), expected[2], base[0], single[0], quiet[0], flush=True)
        result[label] = {"summary": c, "cases": rows}
    with output.open("x") as f:
        json.dump(result, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    ev.pe.ev.inputs(p)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=12288)
    run(**vars(p.parse_args()))
