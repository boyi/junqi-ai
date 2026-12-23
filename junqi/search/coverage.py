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


def screen(value, v, evidence, guesses, weights, *, defend=False, strata=None):
    """Score action averages. Never choose a different move for each world."""
    actions = sorted(a for a, p in weights.items() if p)
    results = []
    threats = dict.fromkeys(actions, 0)
    for guess in guesses:
        board = list(v.board)
        for cell, token in evidence.at.items():
            board[cell] = -guess[token]
        if defend:
            from junqi._engine import raids

            for move, danger in zip(actions, raids(board, v.quiet, actions), strict=True):
                threats[move] += danger
        results.extend(one_ply(board, a, v.quiet) for a in actions)
    live = [x for x in results if isinstance(x, list)]
    estimates = iter(value(torch.tensor(live)).sigmoid().tolist() if live else [])
    scores = dict.fromkeys(actions, 0.0)
    for i, x in enumerate(results):
        scores[actions[i % len(actions)]] += next(estimates) if isinstance(x, list) else x
    # A paired rollout fit gave one ply about 19% of the weight of four
    # plies. Keep the existing deep search scale of seven.
    # An opponent with perfect knowledge of one guessed board might know
    # more than the real opponent. Use a soft penalty, never a legality mask.
    if strata:
        from junqi.search.strata import risk

        extra = risk(v, evidence, strata, actions)
        for a in actions:
            threats[a] = (threats[a] + 2 * len(guesses) * extra[a]) / 3
    low = min(threats.values(), default=0)
    return {
        a: weights[a] * exp(1.3 * (s / len(guesses) - 0.5) - 7 * (threats[a] - low) / len(guesses))
        for a, s in scores.items()
    }
