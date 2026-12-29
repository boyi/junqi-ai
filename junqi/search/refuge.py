"""Check a last mobile piece's retreat against all replies in sampled armies."""

from junqi._engine import defence_lines
from junqi.envs.game import BASES
from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.rescue import Defence
from junqi.search.safety import choices

DRAWS = 16
MODES = ("common", "immediate", "separate")


def eligible(v, move):
    return (
        len(v.actions) > 1
        and v.quiet < 69
        and v.board[move[1]] == 0
        and mobile(v.board, 0) == 1
    )


def alternatives(v, move):
    if not eligible(v, move):
        return []
    proof = Defence(v)
    g = proof.guard
    if g.danger or g.forced or proof.check([move], 2, True):
        return []
    wins, losses, _ = terminal_moves(v, g)
    if wins or prove(v, g.known)[1]:
        return []
    pool = choices(v, guard=g) - losses - g.hangs - {move}
    pool = sorted(m for m in pool if m[1] not in BASES and v.board[m[1]] == 0)
    if not pool:
        return []
    old = analyze(v, move)
    if old.can_win:
        return []
    if not old.can_lose:
        pool = [m for m in pool if not analyze(v, m).can_lose]
    if not pool:
        return []
    for depth in (1, 2, 3):
        pool = [m for m in pool if m not in proof.check([m], depth, False)]
        if not pool:
            return []
        if depth != 2 and proof.check([move], depth, True):
            pool = sorted(proof.check(pool, depth, True))
    return pool


def armies(search, v):
    from junqi.models.contrast import worlds

    cells = Evidence(v.history).at
    rows = []
    for group, board in worlds(search, v, tag="clock072", count=DRAWS):
        if group != len(rows) // DRAWS:
            raise ValueError("unexpected draw order")
        mask = [0] * 60
        for square, token in cells.items():
            mask[square] = 1 << -board[token]
        rows.append(mask)
    if len(rows) != 2 * DRAWS:
        raise ValueError("incomplete paired draws")
    return rows


def failures(v, moves, rows, depth):
    # Singleton ranks, at most two enemy turns. The defence search visits
    # every legal reply without the attack generator's destination filter.
    bad = [set() for _ in moves]
    for i, mask in enumerate(rows):
        held = defence_lines(v.board, mask, v.quiet, moves, depth, True)
        for j, ok in enumerate(held):
            if not ok:
                bad[j].add(i)
    return bad


def counts(indices):
    first = sum(i < DRAWS for i in indices)
    return [first, len(indices) - first]


def common_cover(v, move, rows, lost):
    # A defence found independently in each world may require knowing its
    # hidden ranks. Widen the rank sets over the surviving worlds, then
    # require a single public response plan for that more difficult game.
    merged = [0] * 60
    for i, mask in enumerate(rows):
        if i not in lost:
            for j, bits in enumerate(mask):
                merged[j] |= bits
    if not any(merged):
        return False
    return defence_lines(v.board, merged, v.quiet, [move], 2, True)[0]


def evaluate(search, v, move, prior, mode):
    if mode not in MODES:
        raise ValueError("unknown refuge mode")
    options = alternatives(v, move)
    if not options:
        return None
    moves = [move, *options]
    try:
        rows = armies(search, v)
    except ArithmeticError:
        return {"unavailable": True, "selected": 0}
    immediate = failures(v, moves, rows, 1)
    losses = immediate if mode == "immediate" else failures(v, moves, rows, 2)
    before = counts(losses[0])
    candidates = []
    vetoes = []
    for j, other in enumerate(options, 1):
        if not immediate[j] <= immediate[0]:
            continue
        change = [a - b for a, b in zip(before, counts(losses[j]), strict=True)]
        if min(change) < 4:
            continue
        if mode == "common" and not common_cover(v, other, rows, losses[j]):
            vetoes.append(j)
            continue
        idx = v.actions.index(other)
        candidates.append((min(change), sum(change), prior[idx], -idx, j))
    return {
        "moves": moves,
        "immediate": list(map(counts, immediate)),
        "losses": list(map(counts, losses)),
        "vetoes": vetoes,
        "selected": max(candidates)[-1] if candidates else 0,
    }


def reconsider(search, v, result, prior):
    move = v.actions[result.index(max(result))]
    plan = evaluate(search, v, move, prior, search.refuge)
    if not plan or not plan["selected"]:
        return result
    other = plan["moves"][plan["selected"]]
    return [float(m == other) for m in v.actions]
