"""Only override 061 if both rank estimates prefer the same safe action."""

import torch

from junqi.models.swing import design
from junqi.search.containment import mobility_bounds
from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence
from junqi.search.swing import CHECKPOINTS, alternatives, expendable


def prefer(v, old, candidates, bounds, values, danger, loss_values):
    quiet, *attacks = candidates
    n, low, high = bounds
    margin = 0.025
    # The two scores refer to the learned and flat rank distributions.
    # Require improvement against quiet and the move actually chosen.
    baseline = values[attacks.index(old)] if old != quiet else [0.0, 0.0]
    if n <= high:
        if (
            old != quiet
            and n <= low
            and danger[attacks.index(old)] >= 0.5
            and max(baseline) <= -0.05
        ):
            return quiet
        return old

    best, floor = old, margin
    for i, move in enumerate(attacks):
        if move == old:
            continue
        scores = values[i]
        if min(a - b for a, b in zip(scores, baseline, strict=True)) < margin:
            continue
        if min(scores) < floor or (best != old and min(scores) == floor):
            continue
        if danger[i] >= 0.5:
            if not expendable(v, move, n - high) or loss_values[i] < margin:
                continue
        elif v.quiet < 48 and danger[i] >= 0.25:
            continue
        best, floor = move, min(scores)
    return best


def select(search, v, old, prior):
    if v.quiet not in CHECKPOINTS:
        return old
    low, high = mobility_bounds(Evidence(v.history))
    n = mobile(v.board, 0)
    if n <= high and (n > low or not v.board[old[1]]):
        return old
    candidates = alternatives(v, old, prior)
    if not candidates:
        return old
    x, p = design(search, v, candidates[0], candidates[1:])
    model = search.preference
    estimates = model.estimate(x, p).tolist()
    # Evaluate the one-sided loss branch separately for likely sacrifices.
    loss = torch.zeros_like(p)
    loss[:, :, 1] = 1
    worst = model.estimate(x, loss)[:, 0].tolist()
    return prefer(
        v,
        old,
        candidates,
        (n, low, high),
        estimates,
        p[:, :, 1].amax(1).tolist(),
        worst,
    )


def reconsider(search, v, result, prior):
    old = v.actions[result.index(max(result))]
    new = select(search, v, old, prior)
    if new == old:
        return result
    return [float(m == new) for m in v.actions]
