"""Post-hoc probe for returning after a different piece has been exchanged."""

from junqi._engine import moves

from junqi.envs.game import reconstruct, rotate
from junqi.search.rescue import Defence
from scripts import regroup_search as search
from scripts.assault_search import safe_replacement


def direct(x, y):
    """Block every other cell so the engine cannot traverse a rail detour."""
    board = [11] * 60
    board[x], board[y] = 2, 0
    return (x, y) in moves(board, 0)


def candidate(v, move):
    if len(v.history) < 4 or v.board[move[1]]:
        return False
    a, u, b, w = v.history[-4:]
    x, y = u[1:3]
    # Independent endpoints and a one-step reply. No guess about a hidden
    # engineer's route. The last reply sees the same board in either order.
    return (
        not a[3]
        and not b[3]
        and w[3] == 3
        and w[2] == b[2]
        and move == a[1:3][::-1]
        and len(set(a[1:3] + u[1:3] + b[1:3])) == 6
        and direct(x, y)
    )


def reordered(v, own, side, first, events):
    alt = list(events)
    alt[-4], alt[-2] = events[-2], events[-4]
    for t in (-4, -2):
        pre = reconstruct(own, side, first, alt[:t])
        m = rotate(alt[t][1:3], side)
        if pre.board[m[1]] or m not in pre.actions:
            return None
    q = reconstruct(own, side, first, alt)
    if (q.board, q.actions, q.moved, q.quiet) == (v.board, v.actions, v.moved, v.quiet):
        return alt
    return None


class Trial:
    """One diagnostic per game. All subsequent moves see the real transcript."""

    def __init__(self, base, head):
        self.base, self.head, self.actor = base, head, base.actor
        self.player = search.Trial(base, head, mode="learned")
        self.trace = None

    def step(self, own, side, first, events, state=None):
        move, post = self.player.step(own, side, first, events, state)
        if (
            self.trace
            or post.base.inner is not None
            or (state and state.base.inner is not None)
        ):
            return move, post
        v = reconstruct(own, side, first, events)
        old = rotate(move, side)
        if candidate(v, old) and (alt := reordered(v, own, side, first, events)):
            probe = search.Trial(self.base, self.head, mode="learned")
            action, plan = probe.step(own, side, first, alt, state)
            new = rotate(action, side)
            use = (
                plan == post
                and new != old
                and bool(safe_replacement(v, old, new, Defence(v)))
            )
            self.trace = (len(events) + 1, old, new, use)
            if use:
                move = action
        return move, post
