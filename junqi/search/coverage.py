"""Compare every surviving root move on shared hypothetical positions."""

from math import exp

import torch

from junqi._engine import Game


def one_ply(board, action, quiet):
    """The spatial critic uses only pieces and turn. Keep the draw deadline."""
    game = Game.position(board, 0)
    event = game.step(action)
    # The referee awards a blockade even on quiet ply 70.
    if game.is_terminal():
        return (1 + game.get_rewards()[0]) / 2
    if quiet == 69 and event[3] == 0:
        return 0.5
    return game.get_global_state()[0] + [-1]


def screen(value, v, evidence, guesses, weights):
    """Score action averages. Never choose a different move for each world."""
    actions = sorted(a for a, p in weights.items() if p)
    results = []
    for guess in guesses:
        board = list(v.board)
        for cell, token in evidence.at.items():
            board[cell] = -guess[token]
        results.extend(one_ply(board, a, v.quiet) for a in actions)
    live = [x for x in results if isinstance(x, list)]
    estimates = iter(value(torch.tensor(live)).sigmoid().tolist() if live else [])
    scores = dict.fromkeys(actions, 0.0)
    for i, x in enumerate(results):
        scores[actions[i % len(actions)]] += next(estimates) if isinstance(x, list) else x
    # A paired rollout fit gave one ply about 19% of the weight of four
    # plies. Keep the existing deep search scale of seven.
    return {a: weights[a] * exp(1.3 * (s / len(guesses) - 0.5)) for a, s in scores.items()}
