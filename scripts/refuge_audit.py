"""Independent, offline checks of a short defence using the actual referee.

The caller supplies hypothetical armies compatible with the same information
set. These exhaustive checks are not part of move selection.
"""

from junqi.search.evidence import Evidence
from junqi.search.short_plan import step
from junqi.search.tree import Simulation


def position(v, initial):
    if Simulation(initial, v.history).decision() != v:
        raise ValueError("incompatible player observation")
    board = list(v.board)
    for cell, token in Evidence(v.history).at.items():
        board[cell] = initial[token]
    return board


def losses(board, quiet, move, depth=2):
    """Enemy replies that win even against an informed defender in one army."""
    if depth not in (1, 2):
        raise ValueError("expected one or two opposing turns")
    _, game, q, winner = step(board, 0, move, quiet)
    if winner is not None:
        return []
    away = game.get_global_state()[0]
    forcing = []
    for attack in game.get_legal_actions():
        _, child, left, result = step(away, 1, attack, q)
        if result == 1:
            forcing.append(attack)
        elif result is None and depth == 2:
            after = child.get_global_state()[0]
            if all(losses(after, left, m, 1) for m in child.get_legal_actions()):
                forcing.append(attack)
    return forcing


def exits(v, initial, move, reply):
    """The observation and non-losing follow-ups after one public reply."""
    board = position(v, initial)
    _, away, q, result = step(board, 0, move, v.quiet)
    if result is not None:
        raise ValueError("already terminal")
    event, home, left, result = step(away.get_global_state()[0], 1, reply, q)
    if result is not None:
        raise ValueError("expected a live reply")
    after = home.get_global_state()[0]
    options = {m for m in home.get_legal_actions() if not losses(after, left, m, 1)}
    return event, options


def public_conflicts(v, armies, move):
    """Return lost sample indices and observations with no common safe reply.

    A per-army forced loss is counted separately. In the surviving armies the
    follow-up may depend on both observed events, never on a private rank.
    This exact check keeps the joint rank assignments in each sampled army.
    """
    lost = set()
    responses = {}
    for index, initial in enumerate(armies):
        board = position(v, initial)
        if losses(board, v.quiet, move, 2):
            lost.add(index)
            continue
        own, away, q, outcome = step(board, 0, move, v.quiet)
        if outcome is not None:
            continue
        after = away.get_global_state()[0]
        for reply in away.get_legal_actions():
            event, home, left, outcome = step(after, 1, reply, q)
            if outcome is not None:
                continue
            key = own, event, left
            candidates = set(home.get_legal_actions())
            if key in responses:
                candidates &= responses[key]
            current = home.get_global_state()[0]
            responses[key] = {m for m in candidates if not losses(current, left, m, 1)}
    return lost, [key for key, choices in responses.items() if not choices]
