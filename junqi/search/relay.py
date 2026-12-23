"""Defend against handoffs missed by the single-attacker search."""

import torch

from junqi._engine import raids, relays
from junqi.search.defences import danger, features, predict, sample


def exposure(v, boards, moves):
    solo = danger(v, boards, moves)
    total = danger(v, boards, moves, relays)
    return solo, [t - s for t, s in zip(total, solo, strict=True)]


def safer(solo, extra, i, j):
    return solo[j] <= solo[i] and extra[j] < extra[i]


@torch.no_grad()
def propose(model, value, v, prior, original, e, rows, moves, boards, draw=sample, pooled=False):
    """Compare to the final 020 move, then verify on fresh common draws."""
    if len(moves) < 2 or original not in moves:
        return
    if not any(
        relays(b, v.quiet, [original])[0] and not raids(b, v.quiet, [original])[0]
        for b in boards
    ):
        return
    i = moves.index(original)
    solo, extra = exposure(v, boards, moves)
    candidates = [j for j in range(len(moves)) if safer(solo, extra, i, j)]
    if not candidates:
        return
    # Keep the trained feature distribution. Discount only the additional
    # exposure. This is a ranking heuristic, not a calibrated win probability.
    x = features(value, v, moves, prior, boards, solo, pooled=pooled)
    scores = predict(model, x)[:, 0].tolist()
    adjusted = [s * (1 - n / len(boards)) for s, n in zip(scores, extra, strict=True)]
    j = max(candidates, key=lambda k: (round(adjusted[k], 6), moves[k]))
    gain = adjusted[j] - adjusted[i]
    actions = [original, moves[j]]
    fresh = list(draw(v, e, rows, tag="relay-check", count=32))
    check_solo, check_extra = exposure(v, fresh, actions)
    return dict(
        moves=actions, solo=[solo[i], solo[j]], extra=[extra[i], extra[j]],
        estimated=[scores[i], scores[j]], gain=gain,
        check_solo=check_solo, check_extra=check_extra,
        accept=gain > 0.015 and safer(check_solo, check_extra, 0, 1),
    )
