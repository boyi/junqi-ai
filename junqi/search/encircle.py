"""Finish a public winning line, or test a separate probabilistic blockade."""

from junqi._engine import Game, closing_lines
from junqi.envs.game import BASES
from junqi.search.attack import prove
from junqi.search.balanced import sample
from junqi.search.endgame import mobile
from junqi.search.guard import prefer
from junqi.search.rescue import Defence
from junqi.search.short_plan import plan


def eligible(v):
    # A move cannot create a new opposing piece. In particular this gate
    # stays open throughout any proved two- or three-turn continuation.
    return sum(rank < 0 for rank in v.board) <= 7


def blockades(boards, move):
    """Count immediate wins on the same hypothetical enemies for every move."""
    count = 0
    for board in boards:
        game = Game.position(board, 0)
        game.step(move)
        count += game.result() == (0, "blocked")
    return count


def attempt(v, original, proof, evidence, rows, compare):
    """Only reconsider a quiet move with surplus force and no forced tactic."""
    g = proof.guard
    if (
        g.forced
        or g.danger
        or v.board[original[1]]
        or v.quiet >= 69
        or mobile(v.board, 0) < 3
    ):
        return
    attacks = sorted(m for m in g.allowed if m[1] not in BASES and v.board[m[1]] < 0)
    if not attacks or prove(v, g.known)[1]:
        return
    if rows is None:
        raise ValueError("missing public rank estimates")
    first = list(sample(v, evidence, rows, tag="close", count=32))
    candidates = {m: blockades(first, m) for m in attacks}
    finalists = [m for m, n in candidates.items() if n >= 16]
    if not finalists:
        return
    second = list(sample(v, evidence, rows, tag="close-check", count=32))
    checked = {m: blockades(second, m) for m in finalists}
    safe = proof.check([m for m, n in checked.items() if n >= 16], 3, True)
    if not safe:
        return
    m = min(safe, key=lambda m: (-candidates[m] - checked[m], m))
    if compare:
        # Compare the old move on exactly the favourable subset. Require
        # ONE reply per public outcome across the entire subset, including
        # every legal opponent response. No sampled win counts as a proof.
        support = [b for b in first + second if blockades([b], m)]
        if plan(support, v.quiet, 2, original) is not None:
            return
    return m, (candidates[m], checked[m])


def change(v, original, guard, evidence, estimates, *, mode):
    """All inputs come from one view. Never resolve a tie from a real layout."""
    if not eligible(v) or len(v.actions) < 2 or original in guard.wins:
        return
    proof = Defence(v, guard)
    depth, line = closing_lines(v.board, proof.masks, v.quiet, 3)
    if line:
        if original not in line:
            keep = prefer(set(line), guard.legal - guard.losses)
            keep = prefer(keep, guard.legal - guard.hangs)
            return min(keep), depth, None
        return
    if mode != "proof":
        proposal = attempt(v, original, proof, evidence, estimates, mode == "compare")
        if proposal:
            move, counts = proposal
            return move, 0, counts


def finish(v, result, guard, evidence, rows, mode):
    old = v.actions[result.index(max(result))]
    proposal = change(v, old, guard, evidence, rows, mode=mode)
    if not proposal:
        return result
    return [float(m == proposal[0]) for m in v.actions]
