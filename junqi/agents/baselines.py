"""rule-v1 uses only the moving player's View."""

from junqi.envs.game import CAMPS, View


def threats(v: View):
    if 12 not in v.board:
        return set()
    flag = v.board.index(12)
    # No rail enters HQ. Its two horizontal neighbours and the cell above
    # are the only squares that could capture on the very next turn.
    return {i for i in (flag - 1, flag + 1, flag - 5) if v.board[i] == -13}


def rule(v: View) -> int:
    danger = threats(v)
    targets = [v.board.index(-12)] if -12 in v.board else [1, 3]
    previous = next((e[1:3] for e in reversed(v.history) if e[0] == 0), None)

    def distance(i):
        return min(i // 5 + abs(i % 5 - j) for j in targets)

    def score(action):
        i, j = action
        if v.board[j] == -12:
            return 1000
        if j in danger:
            return 500 + v.board[i]
        return (
            4 * (distance(i) - distance(j))
            - distance(j)
            + 3 * (j in CAMPS)
            + 5 * (v.board[j] < 0)
            + 30 * (j in targets)
            - 18 * (previous == (j, i))
        )

    return max(range(len(v.actions)), key=lambda k: score(v.actions[k]))
