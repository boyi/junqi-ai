"""Matched intervention. Only a referee may construct the second hidden setup."""

from junqi.search.evidence import Evidence
from junqi.search.tree import Simulation


def swap_mine(initial, v, target):
    """Prefer the nearest rear swap with opposite mine status and a fixed flag.

    Both armies must reproduce the same public history, including movements,
    battle results and flag announcements. Do not choose a swap by its outcome.
    """
    if not 0 <= target < 10 or v.moved[target] or v.board[target] != -13:
        raise ValueError("expected a stationary unknown rear piece")
    if Simulation(initial, v.history).decision() != v:
        raise ValueError("incompatible starting observation")
    if initial[target] == -12:
        return None
    options = Evidence(v.history).options
    order = sorted(
        range(10),
        key=lambda j: (abs(j // 5 - target // 5) + abs(j % 5 - target % 5), j),
    )
    for j in order:
        if initial[j] == -12 or (initial[j] == -11) == (initial[target] == -11):
            continue
        if -initial[j] not in options[target] or -initial[target] not in options[j]:
            continue
        board = list(initial)
        board[j], board[target] = board[target], board[j]
        try:
            sim = Simulation(board, v.history)
        except ValueError:
            continue
        if not sim.game.is_terminal() and sim.decision() == v:
            return board
    return None
