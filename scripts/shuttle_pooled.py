"""Recheck a shuttle alert on its recorded board or newly drawn formations."""

import argparse
import json
from pathlib import Path

import torch

from junqi.audit_tactics import inspect
from junqi.envs.game import rotate
from junqi.search.balanced import assignments
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.sampling import opening
from junqi.training.branches import decision
from scripts.check_draws import choose
from scripts.relay_replay import continuation
from scripts.verify_containment import load_pair, read_run


def setups(actor, v, count):
    """Only the player's view is available for the hypothetical replays."""
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    for ranks in assignments(v, e, rows, tag="shuttle", count=count):
        board = opening(v)
        for origin, rank in zip(ORIGINS, ranks, strict=True):
            board[origin] = -rank
        yield board


def audit(actor, opponent, record, ply, *, count=0, alternative=None, all_legal=False):
    side = record["players"].index("a")
    if not 1 <= ply <= len(record["events"]) or record["events"][ply - 1][0] != side:
        raise ValueError("expected a challenger decision")
    v = decision(record, ply - 1)
    move = choose(actor, v)
    if move != rotate(record["events"][ply - 1][1:3], side) or not inspect(v, move)["five_shuttle_moves"]:
        raise ValueError("did not reproduce a shuttle alert")
    allowed = set(v.actions) if all_legal else Guard(v, Evidence(v.history)).allowed
    if move not in allowed or count < 0:
        raise ValueError("invalid choice or sample size")
    if alternative is not None:
        if alternative not in allowed or alternative == move:
            raise ValueError("expected a different allowed move")
        moves = [move, alternative]
    else:
        moves = [move, *sorted(allowed - {move})]
    if count:
        boards = setups(actor, v, count)
    else:
        initial = record["initial"]
        boards = [[-r for r in initial[::-1]] if side else initial]
    for i, board in enumerate(boards):
        lines = [continuation(board, v, m, actor, opponent) for m in moves]
        if not count:
            winner, reason = record["result"]
            score = 0.5 if winner == 2 else float(winner == side)
            if (lines[0]["score"], lines[0]["reason"], lines[0]["length"]) != (
                score, reason, len(record["events"]) - ply + 1
            ):
                raise ValueError("recorded play did not reproduce")
        yield dict(game=record["game"], ply=ply, draw=i if count else None, moves=moves, lines=lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("candidate", "base", "run"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--game", type=int, required=True)
    p.add_argument("--ply", type=int, required=True)
    p.add_argument("--count", type=int, default=0, help="zero for the recorded board")
    p.add_argument("--switch", choices=("pooled", "attack", "blockade"), default="pooled")
    p.add_argument("--all-legal", action="store_true", help="also try the moves excluded by Guard")
    p.add_argument("--alternative", type=int, nargs=2, metavar=("FROM", "TO"))
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, args.switch)
    games = read_run(args.run, "b")[0]
    if not 1 <= args.game <= len(games):
        p.error("game out of range")
    alt = tuple(args.alternative) if args.alternative else None
    for row in audit(new, old, games[args.game - 1], args.ply, count=args.count,
                     alternative=alt, all_legal=args.all_legal):
        print(json.dumps(row), flush=True)
