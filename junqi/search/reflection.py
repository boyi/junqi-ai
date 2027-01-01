"""Left-right alignment of visible positions and their legal action weights."""


def square(i):
    return i if i < 0 else i + 4 - 2 * (i % 5)


def flip(board):
    return tuple(board[square(i)] for i in range(len(board)))


def reflected(h):
    return [
        [s, square(i), square(j), c, square(a), square(b)] for s, i, j, c, a, b in h
    ]


def action(move):
    return tuple(map(square, move))


def average(views, priors):
    left, right = views
    p = dict(zip(left.actions, priors[0], strict=True))
    q = dict(zip(map(action, right.actions), priors[1], strict=True))
    if p.keys() != q.keys():
        raise ValueError("different legal actions after reflection")
    common = {m: (p[m] + q[m]) / 2 for m in p}
    return [common[m] for m in left.actions], [common[action(m)] for m in right.actions]
