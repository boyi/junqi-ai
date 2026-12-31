"""Referee-side deviation audit of the 113/125 regression position."""

import json
from collections import Counter
from functools import cache
from itertools import pairwise, product

import torch
from junqi._engine import Game, moves

from junqi.challenge114 import FILES, ROOT, load
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search.evidence import Evidence
from junqi.search.flag_probe import ProbePlayer
from junqi.search.sampling import match, opening, supported
from junqi.search.tree import Simulation


def position():
    fixture = ROOT / "tests/breakthrough_views.json"
    row = json.loads(fixture.read_text())[-1]
    events = row["events"][:49]
    return reconstruct([0] * 30 + row["own"], 0, events[0][0], events)


def armies(v):
    """One compatible opening per possible pair of HQ ranks and intruder rank."""
    ev = Evidence(v.history)
    known = supported(ev)
    cells = (1, 3, v.history[-1][2])
    for ranks in product(*(sorted(known[i]) for i in cells)):
        if 12 not in ranks[:2]:
            continue
        options = ev.options.copy()
        for i, r in zip(cells, ranks, strict=True):
            options[ev.at[i]] = (r,)
        try:
            army = match(options, sorted(options, key=lambda t: len(options[t])))
        except ValueError:
            continue
        b = opening(v)
        for i, r in army.items():
            b[i] = -r
        if Simulation(b, v.history).decision() != v:
            raise ValueError("non-matching prefix")
        yield b


def paths(v):
    """Independent enumeration on an empty board with the flag and mines."""

    def explore(i, n):
        b = [r if r in (11, 12) else 0 for r in v.board]
        b[i] = -8
        for _, j in moves(b, 1):
            if b[j] == 12:
                yield i, j
            elif n > 1 and not b[j]:
                for tail in explore(j, n - 1):
                    yield (i, *tail)

    yield from explore(v.history[-1][2], 5)


def branch(v, initial, ai, route, decide):
    b = [-r for r in reversed(initial)] if ai else initial
    first = v.history[0][0] ^ ai
    game = Game(b, first)
    own = tuple(private_setup(b, ai))
    events = []
    for p, i, j, o, _, x, y in v.history:
        event = game.step(rotate((i, j), ai))
        if ai:
            x, y = [59 - z if z >= 0 else -1 for z in (y, x)]
        if event != [p ^ ai, *rotate((i, j), ai), o, x, y]:
            raise ValueError("mismatched rotation")
        events.append(tuple(event))
    if reconstruct(own, ai, first, events) != v:
        raise ValueError("private view mismatch")
    pending = None
    for i, j in pairwise(route):
        action, pending = decide(own, ai, first, tuple(events), pending)
        event = game.step(action)
        events.append(tuple(event))
        if game.is_terminal():
            break
        if rotate(action, ai)[1] == i and event[3] in (1, 3):
            return "intercept"
        attack = rotate((i, j), ai)
        if attack not in map(tuple, game.get_legal_actions()):
            return "blocked"
        event = game.step(attack)
        events.append(tuple(event))
        if game.is_terminal():
            break
        if event[3] in (2, 3):
            return "intercept"
    if not game.is_terminal() or game.result()[0] == 2:
        raise ValueError("unexpected route ending")
    return "win" if game.result()[0] == ai else "loss"


def audit(v, step):
    # Never key decisions on the referee's hidden completion.
    decide = cache(step)
    rows = list(armies(v))
    results = Counter()
    for route in paths(v):
        for initial in rows:
            left = branch(v, initial, 0, route, decide)
            right = branch(v, initial, 1, route, decide)
            if left != right:
                raise ValueError("rotation changed route result")
            results[left] += 1
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    view = position()
    _, base = load()
    candidate = ProbePlayer(*(ROOT / name for name in FILES))
    print("114", audit(view, base.player.step))
    print("116", audit(view, candidate.step))
