"""Consider engineering support before an officer closes a possible approach."""

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.search.blockade import analyze
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.mine_risk import uncertain
from junqi.search.pursuit import screen
from junqi.search.retreat import exposed


def targets(v, old):
    """Which still hidden pieces could this officer attack from the new square?"""
    i, d = old
    if (
        not 7 <= v.board[i] <= 9
        or v.board[d]
        or v.quiet >= 12
        or len(v.history) > 90
        or d in BASES
    ):
        return ()
    b = after(list(v.board), i, d)
    next_moves = moves(b, 0)
    threat = {
        j
        for a, j in next_moves
        if a == d and j < 10 and v.board[j] == -13 and not v.moved[j]
    }
    ready = {j for a, j in next_moves if b[a] == 1}
    return tuple(sorted(threat - ready))


def routes(v, cells):
    """Either probe now, or prepare the exact target with a quiet move."""
    paths = {j: [] for j in cells}
    if not cells or 1 not in v.board:
        return {}
    for a, j in v.actions:
        if j in paths and v.board[a] == 1:
            paths[j].append((a, j))
    empty = {j for j in paths if not paths[j]}
    if empty:
        b = list(v.board)
        for i, d in v.actions:
            if b[d] or d in BASES:
                continue
            y = after(b, i, d)
            for j in sorted({k for s, k in moves(y, 0) if k in empty and y[s] == 1}):
                paths[j].append((i, d))
    return {j: ms for j, ms in paths.items() if ms}


def protect(v, old, paths, g):
    if (
        not paths
        or g.danger
        or g.forced
        or g.probes
        or g.mates
        or analyze(v, old).can_win
    ):
        return {}
    # Do not give up a defence, park an engineer where it could be taken,
    # or leave the officer itself available for an immediate clean capture.
    options = sorted({m for ms in paths.values() for m in ms})
    safe = screen(v, old, options)
    keep = set()
    for m in sorted(safe):
        if v.board[m[1]]:
            # The fight could remove the engineer. The unchanged board alone
            # cannot certify safety for the officer in this case.
            if not _survives(v, g, m, old[0]):
                continue
        elif exposed(g, m, old[0]) or exposed(g, m, m[0]):
            continue
        keep.add(m)
    return {
        j: [m for m in ms if m in keep]
        for j, ms in paths.items()
        if keep.intersection(ms)
    }


def _survives(v, g, m, officer):
    from junqi.search.evidence import combat

    i, j = m
    for outcome in {combat(1, rank) for rank in g.known[j]}:
        b = g.possible.copy()
        b[i] = 0
        if outcome != 2:
            b[j] = 0 if outcome == 3 else 1
        for a, ranks in g.known.items():
            if a == j and outcome != 2:
                continue
            before = b[a]
            for rank in ranks:
                if a == j and combat(1, rank) != outcome:
                    continue
                if rank >= 11 or combat(rank, v.board[officer]) != 1:
                    continue
                b[a] = -rank
                if (a, officer) in moves(b, 1):
                    return False
            b[a] = before
    return True


def offers(v, old, cells=None):
    cells = targets(v, old) if cells is None else cells
    if not cells:
        return None
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    cells = [j for j in cells if uncertain(g, j)]
    if not cells:
        return None
    raw = routes(v, cells)
    return ev, g, cells, raw, protect(v, old, raw, g)
