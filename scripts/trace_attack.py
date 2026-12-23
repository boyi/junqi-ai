"""Audit first divergences on untouched formations and fixed continuation policies."""

import argparse
import json
from pathlib import Path

import torch

from junqi._engine import attack_support
from junqi.envs.game import replay
from junqi.search.balanced import sample
from junqi.search.evidence import Evidence
from junqi.training.branches import decision
from junqi.training.paired import branches
from scripts.defence_effects import effects
from scripts.teacher_races import play
from scripts.verify_containment import divergence, load_pair, read_run


def support(v, actor, moves):
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    boards = list(sample(v, e, rows, tag="independent-attack", count=64))
    return attack_support(v.board, v.quiet, boards, moves)


def trace(new, old, games, row, seed, switch):
    n = row["game"]
    game, other = games[n - 1], games[(n - 1) ^ 1]
    info = divergence(game, other, new, old, switch)
    if not info or any(row[k] != json.loads(json.dumps(x)) for k, x in info.items()):
        raise ValueError("changed decision or mismatched game")
    k = row["ply"] - 1
    v = decision(game, k)
    moves = list(map(tuple, row["moves"]))
    estimate = support(v, new, moves)
    # Restore the actual ranks only after both the policy and independent
    # estimates have committed. All subsequent play uses masked observations.
    side = game["players"].index("a")
    board = replay(game, k).get_global_state()[0]
    initial = game["initial"]
    if side:
        board = [-r for r in board[::-1]]
        initial = [-r for r in initial[::-1]]
    actual = [bool(n) for n, _ in attack_support(v.board, v.quiet, [board], moves)]
    realised = row["won"] and row["left"] <= 5
    labels = []
    for action in moves:
        a, b, c = branches(v, [action], [initial] * 3)
        labels.append([play(old, a, False), play(old, b, True), play(new, c, True)])
    return dict(**effects(new, old, games, row, seed), moves=moves,
                estimated=estimate, actual=actual, realised=realised, teachers=labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("candidate", "base", "summary"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=411600)
    p.add_argument("--switch", choices=("forcing", "attack", "follow", "blockade"), default="attack")
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, args.switch)
    folder = None
    for i, row in enumerate(json.loads(args.summary.read_text())["changes"]):
        if folder != row["folder"]:
            folder = row["folder"]
            games = read_run(Path(folder), "b")[0]
        print(json.dumps(trace(new, old, games, row, args.seed + i, args.switch)), flush=True)
