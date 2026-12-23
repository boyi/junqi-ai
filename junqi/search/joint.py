"""Structured belief over the flag and all three mines, including dead tokens."""

from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate, combinations

import torch
from torch.nn.functional import one_hot

from junqi.search.evidence import ORIGINS
from junqi.search.sampling import match

LAYOUTS = tuple(
    (f, *mines) for f in (1, 3) for mines in combinations([i for i in range(10) if i != f], 3)
)
# Original squares, irrespective of whether a piece still occupies them.
CODES = torch.tensor(
    [[2 if i == f else int(i in mines) for i in range(10)] for f, *mines in LAYOUTS]
)
INDICATORS = one_hot(CODES, 3).float().flatten(1)
MINES, FLAGS = INDICATORS[:, 1::3], INDICATORS[:, 2::3]
NEAR = torch.tensor([len(set(m) & {f - 1, f + 1, f + 5}) for f, *m in LAYOUTS]).float()
SHIELD = (NEAR == 3).float()
OFF_AXIS = MINES[:, [0, 4, 5, 7, 9]].sum(1)


def design(pred, options):
    """Features and per-token feasibility for all 168 layouts in a batch."""
    p = pred[:, :10]
    probs = torch.cat((p[:, :, :10].sum(-1, keepdim=True), p[:, :, 10:]), -1)
    gate = options[:, :10]
    valid = torch.cat((gate[:, :, :10].any(-1, keepdim=True), gate[:, :, 10:].bool()), -1)
    mask = valid.float().flatten(1) @ INDICATORS.T == 10
    logs = probs.clamp_min(1e-7).log()
    odds = logs[:, :, 1:] - logs[:, :, :1]
    mine, flag = odds[:, :, 0] @ MINES.T, odds[:, :, 1] @ FLAGS.T
    shield = SHIELD.expand_as(mine)
    support = (probs[:, :, 1] @ MINES[SHIELD.bool()].T).amax(1, keepdim=True)
    confidence = (probs[:, 1, 2] - probs[:, 3, 2]).abs().unsqueeze(1) * 0.5
    terms = [
        mine,
        flag,
        shield,
        NEAR.expand_as(mine),
        OFF_AXIS.expand_as(mine),
        shield * mine,
        shield * flag,
        shield * support,
        shield * confidence,
    ]
    return torch.stack(terms, -1), mask


def restrict(prefs, layout):
    """Assign the four immobile tokens. All other tokens occupy ranks 1 to 10."""
    flag, *mines = layout
    active = {t: [r for r in choices if r <= 10] for t, choices in prefs.items()}
    active[flag] = [12] if 12 in prefs[flag] else []
    for i in mines:
        active[i] = [11] if 11 in prefs[i] else []
    return active


@lru_cache(maxsize=512)
def feasible(options, candidates):
    """Drop locally possible placements which cannot complete a full army."""
    prefs = dict(zip(ORIGINS, options, strict=True))
    memo = {}
    keep = []
    for k in candidates:
        # Removing four tokens with identical multisets of possible ranks
        # leaves the same matching problem, even when the squares differ.
        key = tuple(sorted(tuple(sorted(prefs[t])) for t in LAYOUTS[k]))
        if key not in memo:
            fixed = restrict(prefs, LAYOUTS[k])
            try:
                match(fixed, sorted(ORIGINS, key=lambda t: len(fixed[t])))
                memo[key] = True
            except ValueError:
                memo[key] = False
        if memo[key]:
            keep.append(k)
    return tuple(keep)


class Joint:
    """Use one distribution for tactical marginals and simulated layouts."""

    def __init__(self, evidence, pred, weights):
        options = torch.tensor([evidence.features()])[:, :, 4:]
        x, mask = design(pred[None], options)
        candidates = tuple(mask[0].nonzero().flatten().tolist())
        self.ids = feasible(tuple(frozenset(evidence.options[t]) for t in ORIGINS), candidates)
        if not self.ids:
            raise ValueError("no compatible flag and mine layout")
        indices = list(self.ids)
        scores = (x[0, indices].double() @ weights.double()).softmax(0)
        self.cdf = tuple(accumulate(scores.tolist()))
        mass = (scores @ INDICATORS[indices].double()).reshape(10, 3)
        # Preserve the conditional distribution among mobile ranks.
        updated = pred.double().clone()
        mobile = updated[:10, :10]
        # Numerical underflow must not eliminate a feasible mobile rank.
        mobile.clamp_min_(1e-30).mul_(options[0, :10, :10])
        mobile *= mass[:, :1] / mobile.sum(1, keepdim=True).clamp_min(1e-30)
        updated[:10, 10:] = mass[:, 1:]
        self.rows = updated.tolist()

    def draw(self, rng):
        idx = bisect_right(self.cdf, rng.random() * self.cdf[-1])
        return LAYOUTS[self.ids[min(idx, len(self.ids) - 1)]]
