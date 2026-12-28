"""Sample all original identities together under the finite rank inventory."""

from zlib import crc32

from junqi._engine import armies
from junqi.search.evidence import ORIGINS
from junqi.search.sampling import token_support


def weights(evidence, rows):
    """Prune globally impossible ranks before flooring tiny model estimates."""
    support = token_support(evidence)
    if any(not 0 <= p <= 1 for row in rows for p in row):
        raise ValueError("invalid rank probability")
    # Tiny CPU differences can change the entire randomized rounding path.
    # Limit precision only at the quota input, never in tactical scoring.
    if evidence.stable_sampling:
        rows = [[round(p, 3) for p in row] for row in rows]
    return [
        [max(p, 1e-7) if r in support[t] else 0.0 for r, p in enumerate(row, 1)]
        for t, row in zip(ORIGINS, rows, strict=True)
    ]


def assignments(v, evidence, rows, *, tag="defence", count=16):
    """Return a repeatable batch. Captured tokens still use rank slots."""
    seed = crc32(str((v.board, v.history, "balanced", tag)).encode())
    return armies(weights(evidence, rows), count, seed)


def sample(v, evidence, rows, *, tag="defence", count=16):
    cells = [(cell, ORIGINS.index(t)) for cell, t in evidence.at.items()]
    try:
        batch = assignments(v, evidence, rows, tag=tag, count=count)
    except ArithmeticError:
        # Near-singular rank predictions may fail the numeric quota check.
        # Fall back to exact matching for the entire batch, never a partial one.
        from junqi.search.defences import sample as matched

        yield from matched(v, evidence, rows, tag=tag, count=count)
        return
    for ranks in batch:
        board = list(v.board)
        for cell, k in cells:
            board[cell] = -ranks[k]
        yield board
