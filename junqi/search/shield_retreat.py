"""Test a second quiet proposal in exposed two-piece endings."""

from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.initiative import draw
from junqi.search.refuge import common_cover, counts, failures
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.shield import query, targets


def prefer_retreat(search, v, proposal, alternate):
    """Choose once for the whole information set, never per sampled army."""
    if proposal not in v.actions:
        raise ValueError("illegal proposal")
    if (
        v.board[proposal[1]]
        or v.quiet >= 68
        or len({i for i, _ in v.actions}) != 2
        or not targets(v)
    ):
        return proposal
    proof = Defence(v)
    g = proof.guard
    if g.danger or g.forced or proof.check([proposal], 2, True):
        return proposal
    e = Evidence(v.history, stable_sampling=True)
    if query(v, e) is None or terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return proposal
    if analyze(v, proposal).can_win:
        return proposal
    other = alternate(v)
    if other not in v.actions:
        raise ValueError("illegal alternate")
    if other == proposal or v.board[other[1]]:
        return proposal
    if other not in choices(v, guard=g) - g.hangs - g.losses - g.waste:
        return proposal
    if analyze(v, other).can_lose or proof.check([other], 3, False):
        return proposal
    moves = [proposal, other]
    for tag in ("quiet077", "quiet077-confirm"):
        try:
            samples = draw(search, v, tag)
        except ArithmeticError:
            return proposal
        masks = []
        for b in samples:
            row = [0] * 60
            for cell, token in e.at.items():
                row[cell] = 1 << -b[token]
            masks.append(row)
        before, after = failures(v, moves, masks, 1)
        if not after <= before:
            return proposal
        old, new = failures(v, moves, masks, 2)
        if min(a - b for a, b in zip(counts(old), counts(new), strict=True)) < 4:
            return proposal
        if not common_cover(v, other, masks, new):
            return proposal
    return other
