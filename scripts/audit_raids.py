"""Hindsight only. Locate alternatives against the actual attack, never train on them."""

import argparse
from collections import Counter
from pathlib import Path

from junqi._engine import Game, raids
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.training.storage import records


def audit(record, totals):
    replay(record)
    b, first = record["initial"], record["first"]
    game = Game(b, first)
    memories = [Memory(private_setup(b, p), p, first) for p in (0, 1)]
    for event in record["events"]:
        p = event[0]
        c = totals[record["players"][p]]
        c["decisions"] += 1
        board, _, clock = game.get_global_state()
        if p:
            board = [-x for x in board[::-1]]
        action = rotate(event[1:3], p)
        if raids(board, clock, [action])[0]:
            c["threatened"] += 1
            v = memories[p].decision()
            g = Guard(v, Evidence(v.history))
            wins, losses, _ = terminal_moves(v, g)
            if not (g.danger or g.forced or wins):
                choices = sorted(g.allowed - losses)
                if not all(raids(board, clock, choices)):
                    c["alternative"] += 1
        for m in memories:
            m.push(event)
        game.step(tuple(event[1:3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    totals = {"a": Counter(), "b": Counter()}
    for f in parser.parse_args().files:
        for r in records(f):
            audit(r, totals)
    print(totals)
