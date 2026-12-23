"""Audit whether different feasible formations admit ONE short public strategy."""

from collections import defaultdict

from junqi._engine import Game


def step(board, side, action, quiet):
    """A fresh position plus the real clock. A blockade precedes a quiet draw."""
    g = Game.position(board, side)
    event = tuple(g.step(action))
    clock = quiet + 1 if event[3] == 0 else 0
    outcome = g.result()[0] if g.is_terminal() else (2 if clock >= 70 else None)
    return event, g, clock, outcome


def plan(boards, quiet, turns, proposal=None):
    """Enumerate the finite set exactly, without mixing ranks across worlds.

    Returns a first move or None. This audit ranges over ALL own actions and
    replies up to the requested horizon. All samples must share a public view.
    """
    if not boards or not 1 <= turns <= 3 or not 0 <= quiet < 70:
        raise ValueError("expected live worlds and one to three turns")
    views = {tuple(max(-1, r) for r in board) for board in boards}
    if len(views) != 1:
        raise ValueError("different visible boards")
    first = Game.position(boards[0], 0)
    moves = first.get_legal_actions()
    if proposal is not None:
        if proposal not in moves:
            raise ValueError("illegal proposed action")
        moves = [proposal]
    # Try attacks on HQ and captures first, with no private information.
    visible, = views
    moves.sort(key=lambda a: (a[1] not in (1, 3), visible[a[1]] == 0, a[1]))
    for move in moves:
        if wins(boards, quiet, turns, move):
            return move


def wins(boards, quiet, turns, move):
    histories = defaultdict(list)
    for board in boards:
        action, g, clock, winner = step(board, 0, move, quiet)
        if winner == 0:
            continue
        if turns == 1 or winner is not None:
            return False
        after = g.get_global_state()[0]
        for reply in g.get_legal_actions():
            event, child, left, winner = step(after, 1, reply, clock)
            if winner is not None:
                return False
            histories[action, event, left].append(child.get_global_state()[0])
    return all(plan(group, clock, turns - 1) is not None
               for (_, _, clock), group in histories.items())
