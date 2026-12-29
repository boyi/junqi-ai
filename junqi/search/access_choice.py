"""Select one comparison per decision without looking ahead in the game log."""


def select(paths, prior):
    if not paths:
        return None

    def priority(j):
        m = paths[j]
        return m[1] == j, prior[m], -j

    return max(paths, key=priority)


def replayed(v, m):
    return (
        not v.board[m[1]]
        and any(
            not e[0] and not e[3] and (tuple(e[1:3]) == m or tuple(e[1:3]) == m[::-1])
            for e in v.history[-min(8, v.quiet) :]
        )
        if v.quiet
        else False
    )
