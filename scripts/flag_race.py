"""Check for short counterattacks on committed candidate moves, offline only."""

import argparse
import json
from pathlib import Path

import torch

from junqi._engine import moves, relays
from junqi.envs.game import replay
from junqi.search.balanced import sample
from junqi.search.coverage import one_ply
from junqi.search.evidence import Evidence
from junqi.training.branches import decision
from scripts.check_draws import choose
from scripts.verify_containment import load_pair, read_run


def attack(board, quiet, action):
    """After this move, can we force a short win against EVERY legal response?"""
    after = one_ply(board, action, quiet)
    if not isinstance(after, list):
        return after == 1
    clock = 0 if board[action[1]] else quiet + 1
    opponent = [-r for r in reversed(after[:60])]
    replies = moves(opponent, 0)
    if not replies:
        raise ValueError("expected live position after the first move")
    return all(relays(opponent, clock, replies))


def predict(actor, v, actions):
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    boards = list(sample(v, e, rows, tag="counterattack", count=32))
    wins = [[attack(b, v.quiet, m) for m in actions] for b in boards]
    losses = [relays(b, v.quiet, actions) for b in boards]
    return dict(wins=list(map(sum, zip(*wins))), losses=list(map(sum, zip(*losses))))


def inspect(new, old, game, row):
    k = row["ply"] - 1
    side = game["players"].index("a")
    if not 0 <= k < len(game["events"]) or game["events"][k][0] != side:
        raise ValueError("expected challenger decision")
    v = decision(game, k)
    actions = [choose(policy, v) for policy in (old, new)]
    if actions != list(map(tuple, row["moves"])):
        raise ValueError("reference moves changed")
    report = predict(new, v, actions)
    board = replay(game, k).get_global_state()[0]
    if side:
        board = [-r for r in board[::-1]]
    report["actual_win"] = [attack(board, v.quiet, m) for m in actions]
    report["actual_loss"] = relays(board, v.quiet, actions)
    if report["actual_loss"] != row["actual_relay"]:
        raise ValueError("wrong exposure label")
    return dict(folder=row["folder"], game=row["game"], ply=k + 1, **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("candidate", "base", "summary"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "pooled")
    folder = None
    for row in json.loads(args.summary.read_text())["changes"]:
        if folder != row["folder"]:
            folder = row["folder"]
            games, _ = read_run(Path(folder), "b")
        print(json.dumps(inspect(new, old, games[row["game"] - 1], row)), flush=True)
