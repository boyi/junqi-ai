"""After-action referee. Separate exposed officers from the attacks actually played."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game, moves

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import margin
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard, after
from scripts import reexposure_games as games
from scripts.paired_reserve_replies import verified114


def free(board, legal, *, officers=True):
    """Referee-only. Is a capture, by default of rank 5..8, safe from even a trade?"""
    result = set()
    for i, j in legal:
        r = -board[i]
        if (
            not board[j]
            or (officers and not 5 <= board[j] <= 8)
            or combat(r, board[j]) != 1
        ):
            continue
        reply = after(board, i, j)
        if not any(
            z == j and combat(reply[x], r) in (1, 3) for x, z in moves(reply, 0)
        ):
            result.add((i, j))
    return result


def audit(b, f, h):
    """One row per quiet friendly move with a reply. No value is fed back into play."""
    env = Game(b, f)
    for t, e in enumerate(h):
        before = env.get_global_state()[2]
        if env.step(tuple(e[1:3])) != list(e):
            raise ValueError("referee mismatch")
        if e[0] or e[3] or env.is_terminal():
            continue
        board, side, _ = env.get_global_state()
        if side != 1:
            raise ValueError("expected enemy move")
        options = free(board, env.get_legal_actions())
        r = h[t + 1]
        hit = tuple(r[1:3]) in options
        if hit and r[3] != 1:
            raise ValueError("capture label mismatch")
        yield t, before, options, hit
    if not env.is_terminal():
        raise ValueError("unfinished")


@torch.no_grad()
def forecast(actor, own, f, h):
    """Only this side's initial setup, public events so far, and its chosen move."""
    a = Memory(own, 0, f)
    b = Memory(own[::-1], 1, 1 - f)
    for t, event in enumerate(h):
        p, i, j = event[:3]
        if not p and t >= 8 and not a.board[j] and a.quiet < 60:
            v = a.decision()
            if b.decision() != v:
                raise ValueError("private views differ")
            e = Evidence(v.history)
            g = Guard(v, e)
            m = i, j
            full = margin.forecast(actor, v, e, g, whole=True)
            local = {x: row for x, row in full.items() if x >= 30 and v.moved[x]}
            # Isolate the effect of extending to the entire board at a fixed threshold.
            yield (
                t,
                (
                    margin.exposed(g, local, m) >= 1,
                    margin.exposed(g, full, m) >= 1,
                    margin.propose(actor, v, m) is not None,
                ),
            )
        a.push(event)
        b.push(reverse(event))


def tally(actor, b, f, h):
    warnings = dict(forecast(actor, private_setup(b, 0), f, h))
    result = Counter(games=1)
    for t, quiet, opts, hit in audit(b, f, h):
        if t < 8 or quiet >= 60:
            continue
        flags = warnings.pop(t)
        keys = ["all"]
        keys.extend(
            k
            for k, a in zip(("intruder", "whole", "proposal"), flags, strict=True)
            if a
        )
        if any(j == h[t][2] for _, j in opts):
            keys.append("landed")
        for k in keys:
            result[k] += 1
            result[k + "_chance"] += bool(opts)
            result[k + "_taken"] += hit
    # A final quiet move can end the game by immobilization, so there is no reply.
    if set(warnings) - {len(h) - 1}:
        raise ValueError("misaligned forecasts")
    return result


def human(path):
    for r in verified114(path):
        side = 1 - r["side"]
        if r["players"][side] != "a" or r["players"][1 - side] != "human":
            raise ValueError("wrong participants")
        yield games.orient(r["initial"], r["first"], r["events"], side)


def positions(path, opponent):
    if opponent == "human":
        yield from human(path)
    elif opponent == "140":
        for g in games.stream(path):
            for side in (0, 1):
                yield games.orient(g["board"], g["first"], g["events"], side)
    else:
        from scripts.column_games import source

        for g in source([path], True, ("162",)):
            yield g["board"], g["first"], g["events"]


def run(path, opponent):
    torch.set_num_threads(1)
    actor = challenge140.load()[1].player.actor
    total = Counter()
    for b, f, h in positions(path, opponent):
        total.update(tally(actor, b, f, h))
    print(json.dumps(total, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("opponent", choices=("140", "061", "human"))
    run(**vars(p.parse_args()))
