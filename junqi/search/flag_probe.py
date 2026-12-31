"""116. Test a possible HQ now, retaining a marshal to intercept a rush.

Only the most recent intruder moves in the threat model. A successful
interception is not a claim about other enemy pieces or the game's outcome.
"""

from dataclasses import dataclass
from functools import cache

from junqi._engine import moves, rail_hold
from junqi.envs.game import BASES, Action, View, reconstruct, rotate
from junqi.search.breakthrough import BreakthroughPlayer
from junqi.search.endgame import terminal_moves
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import opening


@dataclass(frozen=True)
class Step:
    move: Action
    # Same advance always gets the same reply, independently of hidden ranks.
    branches: tuple[tuple[Action, "Step"], ...] = ()


@dataclass(frozen=True)
class Pending:
    previous: View
    plan: Step


def routes(board, cell):
    """Overapproximate five moves by a non-engineer. Keep our flag and mines.

    Removing blockers also frees occupied camps. A mine stops every supported
    intruder. Decline the entire search on overflow, never a subset of paths.
    """
    fixed = [x if x in (11, 12) else 0 for x in board]

    @cache
    def walk(i, depth):
        b = fixed.copy()
        b[i] = -9
        lines = []
        for _, j in moves(b, 1):
            if fixed[j] == 12:
                lines.append((j,))
            elif not fixed[j] and depth > 1:
                lines.extend((j, *tail) for tail in walk(j, depth - 1))
            if len(lines) > 128:
                raise OverflowError
        return tuple(lines)

    try:
        return walk(cell, 5)
    except OverflowError:
        return ()


def cover(board, marshal, cell, lines, left):
    """Branch on the observed advance before picking the marshal's response."""
    b = list(board)
    b[cell] = -9
    legal = set(moves(b, 1))
    replies = []
    for j in sorted({line[0] for line in lines}):
        if (cell, j) not in legal or b[j] in (9, 10):
            continue  # Blocked camp, or the attacker is removed on contact.
        if b[j] == 12:
            return None
        after = b.copy()
        after[cell], after[j] = 0, -9
        actions = [a for a in moves(after, 0) if a[0] == marshal]
        if (marshal, j) in actions:
            replies.append(((cell, j), Step((marshal, j))))
            continue
        tails = [line[1:] for line in lines if line[0] == j]
        following = {tail[0] for tail in tails}
        # Occupy the next mandatory stop, or move within reach of it.
        candidates = sorted(actions, key=lambda a: (a[1] not in following, a))
        for action in candidates:
            _, dest = action
            if after[dest]:
                continue
            if following == {dest}:
                branch = ()
            elif left > 1:
                next_board = after.copy()
                next_board[marshal], next_board[dest] = 0, 9
                branch = cover(next_board, dest, j, tails, left - 1)
            else:
                continue
            if branch is not None:
                replies.append(((cell, j), Step(action, branch)))
                break
        else:
            return None
    return tuple(replies)


def start(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    i, j = old
    if v.board[i] != 9 or v.board[j] or j >= 10 or not v.history or v.quiet > 59:
        return None
    away, _, cell, outcome, *_ = v.history[-1]
    if (
        not away
        or cell < 25
        or cell in BASES
        or outcome not in (0, 1)
        or v.board[cell] != -13
    ):
        return None
    board = list(v.board)
    board[i], board[j] = 0, 9
    targets = {
        y for x, y in moves(board, 0) if x == j and y in (1, 3) and board[y] == -13
    }
    probes = [(x, y) for x, y in v.actions if y in targets and v.board[x] < 9]
    if not probes:
        return None
    defence = Defence(v)
    g = defence.guard
    if (
        g.forced
        or g.danger
        or not g.known[cell] <= {7, 8, 9}
        or terminal_moves(v, g)[0]
    ):
        return None
    lines = routes(v.board, cell)
    if not lines or min(map(len, lines)) < 3:
        return None
    pool = choices(v, guard=g)
    for probe in sorted(probes, key=lambda a: (v.board[a[0]], a)):
        if 12 not in g.known[probe[1]] or probe not in pool:
            continue
        if not rail_hold(v.board, defence.masks, v.quiet, probe):
            continue
        # Probe outcomes differ only at the immobile HQ. No continuation
        # requires entering it. Retain the blocker even if both pieces die.
        b = [-11 if r < 0 else r for r in v.board]
        b[probe[0]] = 0
        branches = cover(b, i, cell, lines, 2)
        if branches:
            return Step(probe, branches)
    return None


def resume(v, pending):
    check(v)
    old, plan = pending.previous, pending.plan
    h = v.history
    if (
        len(h) != len(old.history) + 2
        or h[:-2] != old.history
        or h[-2][:3] != (0, *plan.move)
        or h[-1][0] != 1
        or opening(v) != opening(old)
    ):
        raise ValueError("stale interception")
    # An exchange or a failed attack removes the tracked piece.
    if h[-1][3] not in (0, 1):
        return None
    child = dict(plan.branches).get(h[-1][1:3])
    if child is None:
        return None
    if child.move not in v.actions:
        raise ValueError("illegal interception")
    g = Defence(v).guard
    if g.wins or terminal_moves(v, g)[0]:
        return None
    return child


class ProbePlayer(BreakthroughPlayer):
    """Candidate only. Keep the pending plan separate per seat and game."""

    def step(self, own, side, first, events, pending=None):
        if isinstance(pending, Pending):
            v = reconstruct(own, side, first, events)
            plan = resume(v, pending)
            if plan is None:
                return super().step(own, side, first, events)
        else:
            move, state = super().step(own, side, first, events, pending)
            if pending is not None or state is not None or rotate(move, side)[1] >= 10:
                return move, state
            v = reconstruct(own, side, first, events)
            plan = start(v, rotate(move, side))
            if not plan:
                return move, state
        return rotate(plan.move, side), Pending(v, plan) if plan.branches else None
