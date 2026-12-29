"""Check retreats and two-piece attacks against replies in sampled armies."""

from junqi._engine import defence_lines, joint_defence, third_defence
from junqi.envs.game import BASES
from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.rescue import Defence
from junqi.search.safety import choices

DRAWS = 16
FOLLOW = ("follow", "guarded", "tie")
RESERVE = ("reserve", *FOLLOW)
JOINT = ("joint", *RESERVE)
INITIATIVE = ("floor", "late", "initiative", "calibrated")
MODES = ("common", "immediate", "separate", *JOINT, *INITIATIVE)


def eligible(v, move, mode="common"):
    if len(v.actions) < 2 or v.quiet >= 69:
        return False
    if v.board[move[1]] == 0:
        return mobile(v.board, 0) == 1
    # A surviving officer can be permanently boxed in by the flag and a
    # mine. Count pieces with a legal move, not nominally mobile ranks.
    return mode in RESERVE and len({i for i, _ in v.actions}) == 2


def alternatives(v, move, mode="common"):
    if not eligible(v, move, mode):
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
    if v.board[move[1]] != 0:
        if g.mates or move[1] in BASES:
            return []
        pool = sorted(proof.check([m for m in pool if m not in g.waste], 2, True))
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


def break_tie(v, rows, moves, candidates, immediate, losses):
    # Both quiet retreats already have a two-turn public plan. Third-turn
    # results are a per-army risk estimate, not a common strategy.
    first, second = sorted(candidates, reverse=True)[:2]
    a, b = first[-1], second[-1]
    if (
        first[:2] != second[:2]
        or not immediate[b] <= immediate[a]
        or losses[a] != losses[b]
    ):
        return a
    gain = [0, 0]
    for i, mask in enumerate(rows):
        if i in losses[a]:
            continue
        old, new = third_defence(v.board, mask, v.quiet, [moves[a], moves[b]])
        if old is not False and new is not True:
            return a
        if old is False and new is True:
            gain[i // DRAWS] += 1
    return b if min(gain) >= 4 else a


def evaluate(search, v, move, prior, mode):
    if mode not in MODES:
        raise ValueError("unknown refuge mode")
    options = alternatives(v, move, mode)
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
        if (mode == "common" or mode in JOINT) and not common_cover(
            v, other, rows, losses[j]
        ):
            # The cell-wise union adds armies we did not draw. Check
            # the actual sampled combinations before rejecting a move.
            live = [r for i, r in enumerate(rows) if i not in losses[j]]
            if (
                mode == "common"
                or not live
                or not joint_defence(v.board, live, v.quiet, other)[0]
            ):
                vetoes.append(j)
                continue
        idx = v.actions.index(other)
        candidates.append((min(change), sum(change), prior[idx], -idx, j))
    selected = max(candidates)[-1] if candidates else 0
    if mode == "tie" and len(candidates) > 1 and not v.board[move[1]]:
        selected = break_tie(v, rows, moves, candidates, immediate, losses)
    return {
        "moves": moves,
        "immediate": list(map(counts, immediate)),
        "losses": list(map(counts, losses)),
        "vetoes": vetoes,
        "selected": selected,
    }


def next_plan(search, actor, v, move, prior):
    """The follow-up wins ties over starting a different two-turn plan."""
    plan = evaluate(search, v, move, prior, search.refuge)
    if search.refuge not in FOLLOW or (plan and plan.get("unavailable")):
        return plan
    from junqi.search.follow import continuation

    target = plan["moves"][plan["selected"]] if plan and plan["selected"] else move
    return continuation(search, actor, v, move, target, prior) or plan


def reconsider(search, v, result, prior, *, actor=None):
    if search.refuge in INITIATIVE:
        from junqi.search.initiative import reconsider as raid

        return raid(search, actor, v, result, prior)
    move = v.actions[result.index(max(result))]
    plan = next_plan(search, actor, v, move, prior)
    if not plan or not plan["selected"]:
        return result
    other = plan["moves"][plan["selected"]]
    return [float(m == other) for m in v.actions]
