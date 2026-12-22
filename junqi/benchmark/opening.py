"""Compare two layouts with one frozen policy, reversing colors and initiative."""

import argparse
from collections import Counter
import json
import random

import torch

from junqi._engine import Game
from junqi.duel import paired_ci
from junqi.envs.game import LAYOUTS, deal, rotate
from junqi.models.policy import load_actor
from junqi.training.games import Table, play


def early_trap(table, side):
    """After play, check for an officer taking the bait and being bombed immediately."""
    game = Game(table.initial, table.first)
    captured = None
    for event in table.events[:12]:
        player, src, dst, outcome = event[:4]
        board = game.get_global_state()[0]
        if player != side and dst == captured and abs(board[src]) == 10 and outcome == 3:
            return True
        captured = None
        if (
            player == side
            and rotate((src, dst), side)[1] in (25, 29)
            and 6 <= abs(board[src]) <= 9
            and abs(board[dst]) == 2
            and outcome == 1
        ):
            captured = dst
        game.step(tuple(event[1:3]))
    return False


def benchmark(model, layout, opponent, games=1024, seed=81001):
    if games <= 0 or games % 2:
        raise ValueError("positive even game count required")
    torch.set_num_threads(1)
    actor = load_actor(model)
    rng = random.Random(seed)
    scores = []
    outcomes = Counter()
    for start in range(0, games, 64):
        batch = []
        for k in range(start // 2, min(start + 64, games) // 2):
            board = deal(rng, "test", opponent, layout)
            batch.append(Table(2 * k + 1, board, k % 2, ("opponent", "candidate")))
            flipped = [-x for x in reversed(board)]
            batch.append(Table(2 * k + 2, flipped, k % 2, ("candidate", "opponent")))
        play(batch, {"candidate": actor, "opponent": actor}, rng)
        for t in batch:
            side = t.players.index("candidate")
            winner = t.result[0]
            scores.append(0.5 if winner == 2 else float(winner == side))
            outcomes["draw" if winner == 2 else "win" if winner == side else "loss"] += 1
            outcomes["flank_trap"] += int(early_trap(t, side))
    return dict(
        layout=layout,
        opponent=opponent,
        games=games,
        seed=seed,
        outcomes=outcomes,
        score=sum(scores) / games,
        ci95=paired_ci(scores, seed),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="experiments/TACTIC-004/actor.pt")
    parser.add_argument("--layout", choices=LAYOUTS, default="screen")
    parser.add_argument("--opponent", choices=LAYOUTS, default="flank")
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=81001)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))
