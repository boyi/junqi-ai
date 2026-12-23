"""Hindsight only. Locate alternatives against the actual attack, never train on them."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from junqi._engine import Game, raids
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.training.storage import records


def audit(record, totals, *, opponent=None, report=None):
    replay(record)
    b, first = record["initial"], record["first"]
    game = Game(b, first)
    memories = [Memory(private_setup(b, p), p, first) for p in (0, 1)]
    for ply, event in enumerate(record["events"], 1):
        p = event[0]
        label = record["players"][p]
        c = totals[label]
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
                    if opponent is not None:
                        # The counterfactual policy sees only the original masked
                        # observation. Inspect safety only after it commits.
                        other = opponent[label](v)
                        if not raids(board, clock, [other])[0]:
                            c["other_avoids"] += 1
                            if report is not None:
                                report(dict(
                                    game=record["game"], ply=ply, player=label,
                                    move=action, alternative=other,
                                ))
        for m in memories:
            m.push(event)
        game.step(tuple(event[1:3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--compare", type=Path, nargs=2, metavar=("A", "B"),
        help="also test the other policy at each exposed decision",
    )
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    opponent = None
    if args.compare:
        from functools import partial

        from junqi.models.policy import load_actor
        from scripts.check_draws import choose

        torch.set_num_threads(1)
        a, b = map(load_actor, args.compare)
        opponent = {"a": partial(choose, b), "b": partial(choose, a)}
    totals = {"a": Counter(), "b": Counter()}
    for f in args.files:
        findings = []
        for r in records(f):
            audit(r, totals, opponent=opponent, report=findings.append)
        for row in findings:
            print(json.dumps(dict(file=str(f), **row)))
    print(totals)
