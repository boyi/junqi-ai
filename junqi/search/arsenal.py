"""Test the cost of a failed entry against the cost of waiting."""

import torch

from junqi.models.arsenal import probability
from junqi.models.pursuit import conditions, encode, estimate, mask, possible, routes
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.opportunity import incumbent
from junqi.search.pursuit import outcomes, screen


def risk(delta, works, p):
    """Use the worse of observed and reweighted gain, and price downside.

    Never infer the value of an unobserved failure stratum by extrapolation.
    A successful plan can still be worse than the original in the rollouts
    (e.g. if the policy misses the follow-up), so keep the actual deltas.
    """
    win = [d for d, ok in zip(delta, works, strict=True) if ok]
    fail = [d for d, ok in zip(delta, works, strict=True) if not ok]
    raw = sum(delta) / len(delta)
    adjusted = raw
    if win and fail:
        adjusted = p * sum(win) / len(win) + (1 - p) * sum(fail) / len(fail)
    downside = sum(max(0, -d) for d in delta) / len(delta)
    return min(raw, adjusted) - 0.25 * downside


def accept(p, checks):
    if len(checks) != 2 or not all(c and len(c) == 2 for c in checks):
        return False
    floor = min(min(c) for c in checks)
    # If waiting looks equally good at both horizons, prefer to finish.
    return floor > 0.01 or (p >= 0.8 and floor >= -0.005)


def assess(actor, v, ev, moves, prior, constraint, p):
    checks = []
    for k, rows in enumerate((prior[0].tolist(), incumbent(actor.search, v, ev))):
        batch = outcomes(actor, v, ev, moves, rows, "pursuit-" + str(k))
        if batch is None:
            return []
        samples, margins = batch
        # Referee in sampled worlds only. The two policies have already
        # committed their moves from their own masked views.
        test = [(ORIGINS.index(t), ranks) for t, ranks in constraint.items()]
        works = [all(s[i] in allowed for i, allowed in test) for s in samples]
        checks.append([risk(delta, works, p) for delta in margins])
    return checks


@torch.no_grad()
def recommend(search, actor, v, scores, *, ablate=False):
    moves = routes(v)
    if not moves or scores.count(max(scores)) != 1:
        return None
    original = v.actions[scores.index(max(scores))]
    ev = Evidence(v.history, stable_sampling=True)
    queries = [conditions(v, ev, m) for m in moves]
    masks = torch.tensor([mask(q) for q in queries])
    x = torch.tensor([encode(ev, v)], dtype=torch.float32)
    prior = search.pursuit(x)
    if ablate:
        scores_for_entry = estimate(prior, masks)
    else:
        scores_for_entry = probability(*search.arsenal(x, prior), masks)
    rates = {
        m: s if possible(ev, q) else 0.0
        for m, q, s in zip(moves, queries, scores_for_entry.tolist(), strict=True)
    }
    # An existing attack has to be beaten on both probability and value.
    cutoff = max(0.25, rates.get(original, 0) + 0.15)
    candidates = [m for m in moves if m != original and rates[m] >= cutoff]
    if not candidates:
        return None
    safe = screen(v, original, candidates)
    if not safe:
        return None
    # A promising but unsafe entrance must not hide a second viable route.
    candidates = []
    for move, constraint in zip(moves, queries, strict=True):
        if move not in safe:
            continue
        pair = [original, move]
        p = rates[move]
        checks = assess(actor, v, ev, pair, prior, constraint, p)
        candidates.append(
            {
                "moves": pair,
                "previous": rates.get(original),
                "probability": p,
                "checks": checks,
                "use": accept(p, checks),
            }
        )

    def quality(plan):
        floor = min((min(c) for c in plan["checks"]), default=-1)
        return plan["use"], floor, plan["probability"]

    return max(candidates, key=quality)
