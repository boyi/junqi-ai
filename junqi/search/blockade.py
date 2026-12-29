"""One-turn blockade analysis from the moving player's information set.

After our move, an enemy piece's destinations depend on its own rank and
occupancy. Our mobility after its reply does not depend on the other enemy
ranks. This makes it possible to test *joint* feasibility with rank matching.
"""

from copy import copy
from dataclasses import dataclass

from junqi._engine import moves
from junqi.search.evidence import Evidence, combat
from junqi.search.sampling import match, supported


@dataclass(frozen=True)
class Outlook:
    can_win: bool
    can_lose: bool
    always_exposed: bool


def feasible(options):
    if not all(options.values()):
        return False
    try:
        match(options, sorted(options, key=lambda i: len(options[i])))
        return True
    except ValueError:
        return False


def captures(board, src, dst, rank):
    """The opponent captures the flag or leaves us without a legal move."""
    target = board[dst]
    if target == 12:
        return True
    result = combat(rank, target) if target else 0
    after = board.copy()
    after[src] = 0
    if result != 2:
        after[dst] = 0 if result == 3 else -rank
    # A blockade precedes the quiet draw, even on quiet ply 70.
    return not moves(after, 0)


def replies(board, evidence, known, draw):
    """Classify compatible armies for one outcome of our first move."""
    idle = evidence.options.copy()
    avoid = evidence.options.copy()
    danger = False
    # -13 occupies a square but generates no moves. Give only the source
    # its proposed identity. Other occupied squares keep their original sign.
    for cell, token in evidence.at.items():
        if board[cell] >= 0:
            continue
        active = set()
        losing = set()
        for rank in known[cell]:
            if rank > 10:
                continue
            probe = board.copy()
            probe[cell] = -rank
            answers = moves(probe, 1)
            if answers:
                active.add(rank)
            if not draw and any(captures(probe, cell, j, rank) for _, j in answers):
                losing.add(rank)
        idle[token] = known[cell] - active
        avoid[token] = known[cell] - losing
        danger |= bool(losing)
    # Both checks include ranks consumed by dead pieces. The opponent
    # may use a different piece in each formation. We cannot assume one
    # particular piece is active just because some piece must be.
    return Outlook(feasible(idle), danger, danger and not feasible(avoid))


def analyze(view, move):
    """Test immediate victory and exposure to a winning reply separately."""
    if move not in view.actions:
        raise ValueError("expected legal proposal")
    evidence = Evidence(view.history)
    known = supported(evidence)
    i, j = move
    board = list(view.board)
    board[i] = 0
    if not board[j]:
        board[j] = view.board[i]
        return replies(board, evidence, known, view.quiet == 69)
    outcomes = {}
    for rank in known[j]:
        outcomes.setdefault(combat(view.board[i], rank), set()).add(rank)
    cases = []
    for result, ranks in outcomes.items():
        if result == 4:
            cases.append(Outlook(True, False, False))
            continue
        after = board.copy()
        if result != 2:
            after[j] = 0 if result == 3 else view.board[i]
        branch = copy(evidence)
        branch.options = {**evidence.options, evidence.at[j]: ranks}
        cases.append(replies(after, branch, supported(branch), False))
    return Outlook(
        any(x.can_win for x in cases),
        any(x.can_lose for x in cases),
        all(x.always_exposed for x in cases),
    )


def replacements(view, proposed, mode):
    """Require a certified safe reply to an exposed last mobile piece."""
    from junqi.envs.game import BASES
    from junqi.search.attack import prove
    from junqi.search.endgame import terminal_moves
    from junqi.search.rescue import Defence
    from junqi.search.safety import choices

    if len(view.actions) <= 1 or any(i != proposed[0] for i, _ in view.actions):
        return set()
    proof = Defence(view)
    guard = proof.guard
    if (
        guard.danger
        or guard.forced
        or proposed in guard.probes
        or proof.check([proposed], 1, True)
        or prove(view, guard.known)[1]
    ):
        return set()
    wins, losses, _ = terminal_moves(view, guard)
    if wins:
        return set()
    if mode in ("exact", "forced"):
        outlook = analyze(view, proposed)
        if mode == "forced" and not outlook.always_exposed:
            return set()
        if not outlook.can_lose or outlook.can_win:
            return set()
    elif mode != "cautious":
        raise ValueError("unknown blockade mode")
    pool = (
        choices(view, guard=guard) - losses - guard.losses - guard.hangs - guard.waste
    )
    pool = sorted(m for m in pool if m[1] not in BASES and m != proposed)
    safe = proof.check(pool, 1, True)
    for depth in (2, 3):
        if not safe:
            break
        if proof.check([proposed], depth, True):
            safe = proof.check(sorted(safe), depth, True)
        safe -= proof.check(sorted(safe), depth, False)
    return safe


def reconsider(view, scores, prior, mode):
    best = max(scores)
    if scores.count(best) != 1:
        return scores
    proposed = view.actions[scores.index(best)]
    safe = replacements(view, proposed, mode)
    if not safe:
        return scores
    selected = max(
        (i for i, move in enumerate(view.actions) if move in safe),
        key=lambda i: (scores[i], prior[i]),
    )
    return [float(i == selected) for i in range(len(scores))]
