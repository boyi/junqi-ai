"""Expected positional change on the same rank samples as material exchanges."""

from math import exp, isfinite


def load(values, scale):
    coef = tuple(float(w) for w in values)
    if len(coef) != 24 or any(not isfinite(w) or abs(w) > 4 for w in coef):
        raise ValueError("expected two sets of twelve finite mobility weights")
    if not 0 < scale <= 3:
        raise ValueError("invalid mobility scale")
    return coef, float(scale)


def adjust(ranked, board, worlds, actions, model):
    from junqi._engine import mobility_changes

    weights, scale = model
    changes = mobility_changes(board, worlds, actions, weights)
    for move, delta in zip(actions, changes, strict=True):
        # An association from self-play can be spurious. Limit its influence
        # on the root ordering and never revive a move excluded by the guard.
        ranked[move] *= exp(scale * max(-0.5, min(0.5, delta)))
